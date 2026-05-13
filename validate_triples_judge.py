"""Tier (LLM-as-judge) validation: DeepSeek-V4 judges each triple against evidence + full PDF body.

Runs in stages controlled by --mode:
  extract  — pdfplumber text extraction of Anemia.pdf -> data/ner_validation/anemia_pdf_text.txt
  classify — bucket each triple by evidence language (en | th | mixed)
  smoke    — judge 5 random English-bucket triples; print verdicts + cost
  run      — judge all triples in one bucket (--bucket en|th); writes per-triple JSON

Methodology:
  - One call per triple, evidence sentences batched together (Ahmed & Bethard ACL 2025).
  - Structured JSON output (Ahmed & Bethard 2025: ~+15% judge accuracy).
  - Five-part prompt: role / context / criteria / format / triple-specific (Liu 2025).
  - Chain-of-thought before scoring (G-Eval, Liu 2023).
  - PDF text as static prefix → DeepSeek prompt-cache hits on repeated calls.
  - Bilingual handling: separate per-language buckets per Findings-EMNLP 2025.
"""
from __future__ import annotations
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ner_results_relationships.json"
OUT = ROOT / "data" / "ner_validation"
OUT.mkdir(parents=True, exist_ok=True)
PDF_PATH = ROOT / "Anemia.pdf"
PDF_TXT = OUT / "anemia_pdf_text.txt"
LANG_CACHE = OUT / "triples_language_buckets.json"

THAI_RE = re.compile(r"[฀-๿]")
MODEL = "deepseek-chat"
DEEPSEEK_BASE = "https://api.deepseek.com"
TEMP = 0.0
SEED = 17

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
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        sys.exit("FAIL: DEEPSEEK_API_KEY missing in env (.env not loaded?)")
    return OpenAI(api_key=key, base_url=DEEPSEEK_BASE)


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
    buckets = {"en": [], "th": [], "mixed": [], "empty": []}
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
    print(f"  buckets: en={len(buckets['en'])}  th={len(buckets['th'])}  mixed={len(buckets['mixed'])}  empty={len(buckets['empty'])}")
    return buckets


def build_user_prompt(pdf_text: str, triple: dict) -> str:
    evid = "\n".join(f"  - {s}" for s in triple["evidence_sentences"])
    return f"""# SOURCE DOCUMENT (Thai Society of Hematology, Anemia and Thalassemia Guidelines, 2562/2019)

{pdf_text}

# TRIPLE TO EVALUATE
subject : "{triple['entity_1']}"  (predicted type: {triple['entity_1_type']})
relation: {triple['relation_type']}
object  : "{triple['entity_2']}"  (predicted type: {triple['entity_2_type']})

# EVIDENCE SENTENCES (cached from extractor)
{evid}

# EVALUATION CRITERIA (each independent)
1. entity_1_present       — does subject (or a clean variant) appear in any evidence sentence?
2. entity_2_present       — same check for object.
3. relation_supported     — does the evidence semantically support this exact relation type, or merely co-mention?
4. is_bibliography_noise  — is the supporting evidence a citation/reference string rather than clinical body text?
5. types_correct          — are predicted entity types appropriate for these concepts?
6. supported_by_pdf_body  — looking at the SOURCE DOCUMENT above (not just cached evidence), is this triple supported by clinical body content (not bibliography)?

# OUTPUT
Return JSON only with this exact schema:
{{
  "reasoning": "<<=60 words, step-by-step>",
  "entity_1_present": true|false,
  "entity_2_present": true|false,
  "relation_supported": true|false,
  "is_bibliography_noise": true|false,
  "types_correct": true|false,
  "supported_by_pdf_body": true|false,
  "overall_valid": true|false,
  "confidence": <float 0..1>
}}"""


def judge_one(client, pdf_text: str, triple: dict) -> dict:
    user = build_user_prompt(pdf_text, triple)
    t0 = time.time()
    r = client.chat.completions.create(
        model=MODEL,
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
    cached = getattr(r.usage, "prompt_cache_hit_tokens", None)
    if cached is None:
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


def smoke_test(client, pdf_text: str, triples: list, en_ids: list) -> None:
    random.seed(SEED)
    sample = random.sample(en_ids, k=min(5, len(en_ids)))
    print(f"\n=== SMOKE: judging {len(sample)} English-bucket triples ===")
    out = []
    total_in = total_out = total_cached = 0
    for tid in sample:
        t = triples[tid]
        v = judge_one(client, pdf_text, t)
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
            print(f"  overall_valid={v.get('overall_valid')}  confidence={v.get('confidence')}  bib_noise={v.get('is_bibliography_noise')}")
    smoke_path = OUT / "judge_smoke.json"
    smoke_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {smoke_path.relative_to(ROOT)}")
    # Cost estimate (DeepSeek-chat pricing as of 2025-Q1: ~$0.27/M in non-cache, ~$0.07/M cache hit, ~$1.10/M out)
    cost = (
        (total_in - total_cached) / 1e6 * 0.27
        + total_cached / 1e6 * 0.07
        + total_out / 1e6 * 1.10
    )
    print(f"\ntotals over smoke ({len(sample)} calls): in={total_in:,} out={total_out:,} cached={total_cached:,}")
    print(f"smoke cost ≈ ${cost:.4f}  →  full 926-triple projection ≈ ${cost * 926 / len(sample):.2f}")


def run_full(client, pdf_text: str, triples: list, ids: list, bucket: str) -> None:
    import traceback
    out_path = OUT / f"judge_full_{bucket}.json"
    progress_path = OUT / f"judge_full_{bucket}.progress.json"
    err_log = OUT / f"judge_full_{bucket}.errors.log"
    done = {}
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
            v = judge_one(client, pdf_text, triples[tid])
        except Exception as e:
            n_errors += 1
            with err_log.open("a") as f:
                f.write(f"--- triple_id={tid} i={i} ---\n")
                f.write(traceback.format_exc())
            print(f"  [err triple {tid}] {type(e).__name__}: {e!s:.120}", flush=True)
            time.sleep(2)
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
            cost = ((total_in - total_cached)/1e6*0.27 + total_cached/1e6*0.07 + total_out/1e6*1.10)
            print(f"  [{bucket}] {i}/{len(ids)} done={len(done)} err={n_errors} in={total_in:,} cached={total_cached:,} out={total_out:,} cost≈${cost:.3f}", flush=True)
    out_path.write_text(json.dumps(list(done.values()), indent=2, ensure_ascii=False))
    print(f"wrote {out_path.relative_to(ROOT)}  ({len(done)} judged, {n_errors} errors)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["extract", "classify", "smoke", "run", "all_smoke"])
    ap.add_argument("--bucket", choices=["en", "th"])
    args = ap.parse_args()

    load_dotenv_local()
    triples = json.loads(SRC.read_text())

    if args.mode == "extract":
        extract_pdf()
        return
    if args.mode == "classify":
        classify_by_language()
        return
    pdf_text = extract_pdf()
    buckets = classify_by_language()

    if args.mode == "all_smoke":
        # extract + classify + smoke in one go
        client = make_client()
        smoke_test(client, pdf_text, triples, buckets["en"])
        return
    if args.mode == "smoke":
        client = make_client()
        smoke_test(client, pdf_text, triples, buckets["en"])
        return
    if args.mode == "run":
        if not args.bucket:
            sys.exit("--bucket en|th required for --mode run")
        client = make_client()
        run_full(client, pdf_text, triples, buckets[args.bucket], args.bucket)


if __name__ == "__main__":
    main()
