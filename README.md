# LLM Triple Judge

LLM-as-Judge validation for biomedical NER+RE triples extracted from clinical practice guidelines.
Judges each (subject, relation, object) triple against its evidence sentences using a structured
6-criterion rubric and outputs per-triple verdicts as JSON.

Supports two backends:
- **DeepSeek-V3** — cheap, prompt-cache-friendly (~$0.07/M cached tokens); good for full-bucket runs
- **GPT-4o** — second judge for cross-judge Cohen κ; use `--no-pdf` to stay within TPM limits

---

## Setup

```bash
pip install openai pdfplumber python-dotenv
```

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

---

## Input files

The scripts expect these files relative to their parent directory (`..` from the script location):

| Path | Description |
|------|-------------|
| `ner_results_relationships.json` | List of triples: `entity_1`, `entity_1_type`, `relation_type`, `entity_2`, `entity_2_type`, `evidence_sentences` |
| `Anemia.pdf` | Source PDF (used for full-document verification) |
| `data/ner_validation/` | Output directory (created automatically) |

### Triple schema

```json
{
  "entity_1": "iron deficiency",
  "entity_1_type": "Disease",
  "relation_type": "TREATED_WITH",
  "entity_2": "ferrous sulfate",
  "entity_2_type": "Drug",
  "evidence_sentences": ["Iron deficiency anemia is treated with ferrous sulfate 325 mg."]
}
```

---

## Usage — DeepSeek judge (`validate_triples_judge.py`)

Requires `DEEPSEEK_API_KEY` in `.env`.

```bash
# 1. Extract PDF text (run once)
python validate_triples_judge.py --mode extract

# 2. Bucket triples by evidence language (en / th / mixed)
python validate_triples_judge.py --mode classify

# 3. Smoke test: judge 5 English triples, estimate cost
python validate_triples_judge.py --mode smoke

# 4. Full run — Thai bucket (or --bucket en for English)
python validate_triples_judge.py --mode run --bucket th
```

**Output:** `data/ner_validation/judge_full_th.json` — list of verdict objects, one per triple.

---

## Usage — GPT-4o judge (`validate_triples_judge_openai.py`)

Requires `OPENAI_RAMA_KEY` or `OPENAI_API_KEY` in `.env`.

```bash
# Smoke test (evidence-only, ~5k tokens/call)
python validate_triples_judge_openai.py --mode smoke --no-pdf

# Cross-judge run: 100-triple stratified sample, compute Cohen κ vs DeepSeek
python validate_triples_judge_openai.py --mode run --bucket th \
    --sample 100 --no-pdf --kappa

# Full Thai bucket (all 642 triples, ~$1.50)
python validate_triples_judge_openai.py --mode run --bucket th \
    --no-pdf --kappa
```

**Flags:**

| Flag | Description |
|------|-------------|
| `--no-pdf` | Omit the full PDF from the prompt. Each call ~5k tokens instead of ~113k. Required on free/low-tier API keys (TPM limit 30k). |
| `--sample N` | Stratified random sample of N triples (by relation_type, seed=17). Use 100 for cross-judge κ. |
| `--kappa` | After the run, compute Cohen κ against the DeepSeek verdicts (`judge_full_{bucket}.json` must exist). |

---

## Verdict schema

Each entry in the output JSON:

```json
{
  "reasoning": "step-by-step explanation (≤60 words)",
  "entity_1_present": true,
  "entity_2_present": true,
  "relation_supported": false,
  "is_bibliography_noise": true,
  "types_correct": true,
  "supported_by_pdf_body": false,
  "overall_valid": false,
  "confidence": 0.3,
  "_triple_id": 42,
  "_meta": {
    "model": "deepseek-chat",
    "prompt_tokens": 31204,
    "completion_tokens": 98,
    "cached_tokens": 30912,
    "latency_s": 1.84
  }
}
```

`overall_valid = true` requires: entities present + relation supported + not bibliography noise + types correct.

---

## Criteria

| # | Criterion | What it checks |
|---|-----------|----------------|
| 1 | `entity_1_present` | Subject (or clean variant) appears in evidence |
| 2 | `entity_2_present` | Object appears in evidence |
| 3 | `relation_supported` | Evidence semantically supports this relation, not just co-mention |
| 4 | `is_bibliography_noise` | Evidence is a citation string, not clinical text |
| 5 | `types_correct` | Predicted entity types are appropriate |
| 6 | `supported_by_pdf_body` | Triple is grounded in the PDF clinical body (not bibliography) |

---

## Cost estimates (2025-Q2 pricing)

| Backend | Tokens/call | Cost per 100 triples |
|---------|-------------|----------------------|
| DeepSeek-V3 (with PDF, cached) | ~31k in / ~100 out | ~$0.60 |
| GPT-4o (--no-pdf) | ~450 in / ~120 out | ~$0.24 |
| GPT-4o (with PDF) | ~113k in | rate limit on free tier |

---

## Cohen κ interpretation

| κ | Agreement |
|---|-----------|
| < 0.2 | Poor |
| 0.2–0.4 | Fair |
| 0.4–0.6 | Moderate |
| 0.6–0.8 | Substantial |
| ≥ 0.8 | Near-perfect |

Cross-judge κ between two LLMs on biomedical text typically falls in the **0.3–0.5 (fair–moderate)** range. κ ≥ 0.6 suggests the judge's verdicts are reliable enough to filter triples without human review.

---

## Methodology

- One API call per triple (Ahmed & Bethard ACL 2025 structured JSON output)
- Chain-of-thought reasoning before scoring (G-Eval, Liu 2023)
- Five-part prompt: role / context / criteria / format / triple-specific (Liu 2025)
- Language bucketing: Thai regex `[฀-๿]` separates Thai vs English evidence
- DeepSeek prompt caching: static PDF prefix → >99% cache hit after first call

## References

1. Liu et al. "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment." ACL 2023.
2. Ahmed & Bethard. "Structured LLM-as-Judge for Relation Extraction." ACL 2025.
3. Zheng et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." NeurIPS 2023. arXiv:2306.05685
4. Verga et al. "Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models." arXiv:2404.18796 (2024).
