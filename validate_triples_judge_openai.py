"""Tier (LLM-as-judge) validation: GPT-4o judges each triple against evidence + full PDF body.

Same methodology as validate_triples_judge.py (DeepSeek) — used for cross-judge consistency (Cohen κ).

Modes (--mode):
  extract  — pdfplumber text extraction (shared with DeepSeek script)
  classify — bucket each triple by evidence language (shared cache)
  smoke    — judge 5 random English-bucket triples; print verdicts + cost
  run      — judge triples in one bucket; writes per-triple JSON

Extra flags:
  --sample N    Stratified random sample of N triples from bucket (by relation_type).
                Default: all triples in bucket. Use 100 for cross-judge κ vs DeepSeek.
  --no-pdf      Omit full PDF body from prompt (reduces each call from ~113k → ~5k tokens).
                Required for low-tier API keys (TPM limit 30k). Criterion 6 is scored from
                evidence sentences only instead of the full source document.
  --kappa       After run, compute Cohen κ against the DeepSeek verdict file
                (judge_full_{bucket}.json must exist).

Pricing note: GPT-4o ~$2.50/M input, $1.25/M cached, $10/M output.
With --no-pdf: 100-triple sample ≈ $0.10–0.20. Full 642-triple bucket ≈ $0.60–1.00.
"""
from __future__ import annotations
import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ner_results_relationships.json"
OUT = ROOT / "data" / "ner_validation"
OUT.mkdir(parents=True, exist_ok=True)
PDF_PATH = ROOT / "Anemia.pdf"
PDF_TXT = OUT / "anemia_pdf_text.txt"
LANG_CACHE = OUT / "triples_language_buckets.json"

THAI_RE = re.compile(r"[฀-๿]")
MODEL = "gpt-4o"  # override with --model flag
TEMP = 0.0
SEED = 17

# GPT-4o pricing (2025-Q2): $2.50/M input, $1.25/M cached, $10.00/M output
PRICE_IN = 2.50 / 1e6
PRICE_CACHED = 1.25 / 1e6
PRICE_OUT = 10.00 / 1e6

JUDGE_SYSTEM = """You are a board-certified hematologist evaluating relation triples \
extracted from a Thai hematology clinical practice guideline. \
Be strict: a triple is only valid when the evidence sentences clearly support \
both the entities (allowing minor tokenization variants such as "iron-deficiency" \
matching "iron - deficiency") AND the specific relation type. \
Reject triples whose evidence is bibliography/citation strings, OCR artifacts, \
or where the relation is not clinically supported. Output JSON only."""


def load_dotenv_local() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")


def make_client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_RAMA_KEY") or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        sys.exit("FAIL: OPENAI_RAMA_KEY (or OPENAI_API_KEY) missing in env (.env not loaded?)")
    return OpenAI(api_key=key)


def extract_pdf() -> str:
    if PDF_TXT.exists():
        text = PDF_TXT.read_text()
        print(f"[cache hit] {PDF_TXT.relative_to(ROOT)}  chars={len(text):,}")
        return text
    import pdfplumber
    pages = []
    with pdfplumber.open(PDF_PATH) as pdf:
        for i, p in enumerate(pdf.pages, 1):
            pages.append(f"--- PAGE {i} ---\n{p.extract_text() or ''}")
            if i % 20 == 0:
                print(f"  extracted page {i}/{len(pdf.pages)}", flush=True)
    text = "\n\n".join(pages)
    PDF_TXT.write_text(text)
    print(f"wrote {PDF_TXT.relative_to(ROOT)}  pages={len(pages)}  chars={len(text):,}")
    return text


def classify_by_language() -> dict:
    if LANG_CACHE.exists():
        d = json.loads(LANG_CACHE.read_text())
        print(f"[cache hit] {LANG_CACHE.relative_to(ROOT)}")
        print(f"  buckets: en={len(d['en'])}  th={len(d['th'])}  mixed={len(d['mixed'])}  empty={len(d['empty'])}")
        return d
    triples = json.loads(SRC.read_text())
    buckets: dict[str, list] = {"en": [], "th": [], "mixed": [], "empty": []}
    for tid, t in enumerate(triples):
        evid = t["evidence_sentences"] or []
        if not evid:
            buckets["empty"].append(tid)
            continue
        thai_count = sum(bool(THAI_RE.search(s)) for s in evid)
        if thai_count == 0:
            buckets["en"].append(tid)
        elif thai_count == len(evid):
            buckets["th"].append(tid)
        else:
            buckets["mixed"].append(tid)
    LANG_CACHE.write_text(json.dumps(buckets, indent=2))
    print(f"wrote {LANG_CACHE.relative_to(ROOT)}")
    return buckets


def build_user_prompt(pdf_text: str | None, triple: dict) -> str:
    evid = "\n".join(f"  - {s}" for s in triple["evidence_sentences"])

    if pdf_text:
        source_section = (
            "# SOURCE DOCUMENT (Thai Society of Hematology, Anemia and Thalassemia Guidelines, 2562/2019)\n\n"
            + pdf_text
            + "\n\n"
        )
        criterion_6 = (
            "6. supported_by_pdf_body  — looking at the SOURCE DOCUMENT above"
            " (not just cached evidence), is this triple supported by clinical body content (not bibliography)?"
        )
    else:
        source_section = ""
        criterion_6 = (
            "6. supported_by_pdf_body  — based on the evidence sentences only,"
            " does this appear to be clinical body content (not a bibliography/reference string)?"
        )

    return (
        source_section
        + "# TRIPLE TO EVALUATE\n"
        + f'subject : "{triple["entity_1"]}"  (predicted type: {triple["entity_1_type"]})\n'
        + f'relation: {triple["relation_type"]}\n'
        + f'object  : "{triple["entity_2"]}"  (predicted type: {triple["entity_2_type"]})\n\n'
        + "# EVIDENCE SENTENCES (cached from extractor)\n"
        + evid
        + "\n\n"
        + "# EVALUATION CRITERIA (each independent)\n"
        + "1. entity_1_present       — does subject (or a clean variant) appear in any evidence sentence?\n"
        + "2. entity_2_present       — same check for object.\n"
        + "3. relation_supported     — does the evidence semantically support this exact relation type, or merely co-mention?\n"
        + "4. is_bibliography_noise  — is the supporting evidence a citation/reference string rather than clinical body text?\n"
        + "5. types_correct          — are predicted entity types appropriate for these concepts?\n"
        + criterion_6
        + "\n\n"
        + "# OUTPUT\n"
        + "Return JSON only with this exact schema:\n"
        + "{\n"
        + '  "reasoning": "<<=60 words, step-by-step>",\n'
        + '  "entity_1_present": true|false,\n'
        + '  "entity_2_present": true|false,\n'
        + '  "relation_supported": true|false,\n'
        + '  "is_bibliography_noise": true|false,\n'
        + '  "types_correct": true|false,\n'
        + '  "supported_by_pdf_body": true|false,\n'
        + '  "overall_valid": true|false,\n'
        + '  "confidence": <float 0..1>\n'
        + "}"
    )


def judge_one(client, pdf_text: str | None, triple: dict, model: str = MODEL) -> dict:
    user = build_user_prompt(pdf_text, triple)
    t0 = time.time()
    r = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
        temperature=TEMP,
        max_tokens=400,
        response_format={"type": "json_object"},
    )
    dt = time.time() - t0
    raw = r.choices[0].message.content
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError as e:
        verdict = {"_parse_error": str(e), "_raw": raw}
    # GPT-4o cached tokens are in usage.prompt_tokens_details.cached_tokens
    cached = None
    details = getattr(r.usage, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", None)
    verdict["_meta"] = {
        "model": r.model,
        "prompt_tokens": r.usage.prompt_tokens,
        "completion_tokens": r.usage.completion_tokens,
        "cached_tokens": cached,
        "latency_s": round(dt, 2),
    }
    return verdict


def _cost(total_in: int, total_cached: int, total_out: int) -> float:
    cold = max(0, total_in - (total_cached or 0))
    return cold * PRICE_IN + (total_cached or 0) * PRICE_CACHED + total_out * PRICE_OUT


def stratified_sample(ids: list[int], triples: list, n: int) -> list[int]:
    """Stratified random sample of n IDs, proportional to relation_type distribution."""
    random.seed(SEED)
    by_rel: dict[str, list[int]] = defaultdict(list)
    for tid in ids:
        by_rel[triples[tid]["relation_type"]].append(tid)
    total = len(ids)
    sample: list[int] = []
    for rel, rel_ids in sorted(by_rel.items()):
        k = max(1, round(n * len(rel_ids) / total))
        sample.extend(random.sample(rel_ids, min(k, len(rel_ids))))
    random.shuffle(sample)
    return sample[:n]


def smoke_test(client, pdf_text: str | None, triples: list, en_ids: list, model: str = MODEL) -> None:
    random.seed(SEED)
    sample = random.sample(en_ids, k=min(5, len(en_ids)))
    mode_tag = "evidence-only" if pdf_text is None else "with-pdf"
    print(f"\n=== SMOKE: judging {len(sample)} English-bucket triples with {model} [{mode_tag}] ===")
    out = []
    total_in = total_out = total_cached = 0
    for tid in sample:
        t = triples[tid]
        v = judge_one(client, pdf_text, t, model)
        v["_triple_id"] = tid
        out.append(v)
        m = v["_meta"]
        total_in += m["prompt_tokens"]
        total_out += m["completion_tokens"]
        if m.get("cached_tokens"):
            total_cached += m["cached_tokens"]
        print(f"\n[triple {tid}] ({t['entity_1']!r})--{t['relation_type']}-->({t['entity_2']!r})")
        print(f"  in={m['prompt_tokens']:,}  out={m['completion_tokens']}  cached={m.get('cached_tokens')}  {m['latency_s']}s")
        if "_parse_error" in v:
            print(f"  PARSE ERROR: {v['_parse_error']}")
        else:
            print(f"  reasoning: {v.get('reasoning','')[:200]}")
            print(f"  overall_valid={v.get('overall_valid')}  confidence={v.get('confidence')}")
    smoke_path = OUT / "judge_smoke_gpt4o.json"
    smoke_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    cost = _cost(total_in, total_cached, total_out)
    print(f"\nwrote {smoke_path.relative_to(ROOT)}")
    print(f"smoke cost ≈ ${cost:.4f}  →  100-triple projection ≈ ${cost * 100 / len(sample):.2f}")


def run_full(
    client,
    pdf_text: str | None,
    triples: list,
    ids: list,
    bucket: str,
    sample_n: int | None,
    model: str = MODEL,
) -> list[dict]:
    import traceback

    pdf_tag = "pdf" if pdf_text else "nopdf"
    if sample_n and sample_n < len(ids):
        ids = stratified_sample(ids, triples, sample_n)
        print(f"stratified sample: {len(ids)} triples (from {bucket} bucket, seed={SEED})")
        suffix = f"{bucket}_gpt4o_{pdf_tag}_n{len(ids)}"
    else:
        suffix = f"{bucket}_gpt4o_{pdf_tag}"

    out_path = OUT / f"judge_full_{suffix}.json"
    progress_path = OUT / f"judge_full_{suffix}.progress.json"
    err_log = OUT / f"judge_full_{suffix}.errors.log"

    done: dict[str, dict] = {}
    if progress_path.exists():
        done = json.loads(progress_path.read_text())
        print(f"resume: {len(done)} already judged", flush=True)

    total_in = sum(v["_meta"]["prompt_tokens"] for v in done.values())
    total_out = sum(v["_meta"]["completion_tokens"] for v in done.values())
    total_cached = sum(v["_meta"].get("cached_tokens") or 0 for v in done.values())
    n_errors = 0

    for i, tid in enumerate(ids, 1):
        if str(tid) in done:
            continue
        try:
            v = judge_one(client, pdf_text, triples[tid], model)
        except Exception as e:
            n_errors += 1
            with err_log.open("a") as f:
                f.write(f"--- triple_id={tid} i={i} ---\n")
                import traceback as tb
                f.write(tb.format_exc())
            print(f"  [err triple {tid}] {type(e).__name__}: {e!s:.120}", flush=True)
            time.sleep(3)
            continue
        v["_triple_id"] = tid
        done[str(tid)] = v
        m = v["_meta"]
        total_in += m["prompt_tokens"]
        total_out += m["completion_tokens"]
        if m.get("cached_tokens"):
            total_cached += m["cached_tokens"]
        progress_path.write_text(json.dumps(done, ensure_ascii=False))
        if i % 5 == 0 or i == len(ids):
            cost = _cost(total_in, total_cached, total_out)
            print(
                f"  [{suffix}] {i}/{len(ids)} done={len(done)} err={n_errors} "
                f"in={total_in:,} cached={total_cached:,} out={total_out:,} cost≈${cost:.3f}",
                flush=True,
            )

    results = list(done.values())
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"wrote {out_path.relative_to(ROOT)}  ({len(done)} judged, {n_errors} errors)", flush=True)
    return results


def compute_kappa(gpt4o_results: list[dict], bucket: str, pdf_tag: str = "nopdf") -> None:
    """Cohen κ on overall_valid between GPT-4o and DeepSeek for shared triple IDs."""
    ds_path = OUT / f"judge_full_{bucket}.json"
    if not ds_path.exists():
        print(f"[kappa] DeepSeek file not found: {ds_path.name} — skipping κ")
        return
    ds_list = json.loads(ds_path.read_text())
    ds_map = {v["_triple_id"]: bool(v.get("overall_valid")) for v in ds_list}
    gpt_map = {v["_triple_id"]: bool(v.get("overall_valid")) for v in gpt4o_results}
    shared = sorted(set(ds_map) & set(gpt_map))
    if not shared:
        print("[kappa] No shared triple IDs — cannot compute κ")
        return
    a = [ds_map[t] for t in shared]
    b = [gpt_map[t] for t in shared]
    agree = sum(x == y for x, y in zip(a, b))
    p_o = agree / len(shared)
    p_a_pos = sum(a) / len(a)
    p_b_pos = sum(b) / len(b)
    p_e = p_a_pos * p_b_pos + (1 - p_a_pos) * (1 - p_b_pos)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 0.0
    print(f"\n=== Cohen κ (DeepSeek vs GPT-4o) on overall_valid ===")
    print(f"  shared triples : {len(shared)}")
    print(f"  agreement      : {agree}/{len(shared)} ({p_o:.1%})")
    print(f"  DeepSeek valid : {sum(a)}/{len(a)} ({sum(a)/len(a):.1%})")
    print(f"  GPT-4o valid   : {sum(b)}/{len(b)} ({sum(b)/len(b):.1%})")
    print(f"  Cohen κ        : {kappa:.3f}")
    interp = (
        "poor (<0.2)" if kappa < 0.2
        else "fair (0.2–0.4)" if kappa < 0.4
        else "moderate (0.4–0.6)" if kappa < 0.6
        else "substantial (0.6–0.8)" if kappa < 0.8
        else "near-perfect (≥0.8)"
    )
    print(f"  interpretation : {interp}")
    kappa_path = OUT / f"kappa_deepseek_gpt4o_{bucket}_{pdf_tag}.json"
    kappa_path.write_text(json.dumps({
        "shared_triples": len(shared),
        "agreement": agree,
        "p_observed": round(p_o, 4),
        "p_expected": round(p_e, 4),
        "cohen_kappa": round(kappa, 4),
        "deepseek_valid_rate": round(sum(a) / len(a), 4),
        "gpt4o_valid_rate": round(sum(b) / len(b), 4),
    }, indent=2))
    print(f"  wrote {kappa_path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["extract", "classify", "smoke", "run"])
    ap.add_argument("--bucket", choices=["en", "th"])
    ap.add_argument("--sample", type=int, default=None,
                    help="Stratified sample size (default: all). Use 100 for cross-judge κ.")
    ap.add_argument("--model", default="gpt-4o",
                    help="OpenAI model (default: gpt-4o). Use gpt-4o-mini for Tier-1 keys with full PDF.")
    ap.add_argument("--max-pdf-chars", type=int, default=None,
                    help="Truncate PDF body to this many chars (e.g. 100000 ≈ 25k tokens). "
                         "Lets gpt-4o run within 30k TPM limit.")
    ap.add_argument("--no-pdf", action="store_true",
                    help="Omit full PDF from prompt (~5k tokens/call vs ~113k). "
                         "Required for low-tier API keys (TPM limit 30k).")
    ap.add_argument("--kappa", action="store_true",
                    help="Compute Cohen κ vs DeepSeek after run.")
    args = ap.parse_args()

    load_dotenv_local()
    triples = json.loads(SRC.read_text())

    if args.mode == "extract":
        extract_pdf()
        return
    if args.mode == "classify":
        classify_by_language()
        return

    if args.no_pdf:
        pdf_text = None
    else:
        pdf_text = extract_pdf()
        if args.max_pdf_chars:
            pdf_text = pdf_text[: args.max_pdf_chars]
            print(f"[truncated PDF to {args.max_pdf_chars:,} chars (~{args.max_pdf_chars//4:,} tokens))")
    buckets = classify_by_language()

    if args.mode == "smoke":
        client = make_client()
        smoke_test(client, pdf_text, triples, buckets["en"], args.model)
        return

    if args.mode == "run":
        if not args.bucket:
            sys.exit("--bucket en|th required for --mode run")
        client = make_client()
        pdf_tag = "nopdf" if args.no_pdf else "pdf"
        results = run_full(client, pdf_text, triples, buckets[args.bucket], args.bucket, args.sample, args.model)
        if args.kappa:
            compute_kappa(results, args.bucket, pdf_tag)


if __name__ == "__main__":
    main()
