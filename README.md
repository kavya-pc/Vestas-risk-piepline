# Structured Risk Intelligence Pipeline (Vestas 2025 Slice)

A hybrid layout-aware PDF extraction and evaluation pipeline that turns corporate annual report risk disclosures into validated, grounded JSON (`ReportRiskExtraction`).

## Repository Structure
- **`PLAN.md`** — Product context, primary user, optimization target, assumptions, and explicit V1 cuts.
- **`DESIGN.md`** — Architecture, hybrid PyMuPDF + VLM trade-offs, known refinement areas, and 200+ reports/quarter scaling plan.
- **`STRETCH.md`** — Next-week roadmap (automated section discovery, governance cadence/emerging-risk fields, YoY diffing).
- **`src/`** — Production V1 pipeline:
  - `schema.py` — Pydantic v2 output contract (`ExtractedRisk`, `ReportRiskExtraction`)
  - `router.py` — Layout-based PyMuPDF router (`VLM_PAGE_IMAGE` vs. `TEXT_EXTRACTION`)
  - `prompts.py` — Grounded extraction prompt & multimodal message builder
  - `extractor.py` — OpenAI Structured Outputs caller + telemetry
  - `pipeline.py` — CLI entrypoint
- **`evals/`** — Evaluation harness & regression artifacts:
  - `golden_dataset.json` — 10 ground-truth risks + 6 negative trap items
  - `evaluate.py` — Deterministic metrics + optional `--llm-judge` audit
  - `run_regression_test.py` — Realistic naive-prompt failure-mode test
- **`experiments/`** — Preserved iterative prototypes (layout inspection, routing v1/v2, single-page image/text/dummy tests, deterministic & LLM-judge prototype scripts).
- **`outputs/`** — Saved pipeline extraction runs (`vestas_2025_risks.json` and regression outputs).

## Quickstart

```bash
# 1. Activate virtual environment & ensure OPENAI_API_KEY is set in .env
source .venv/bin/activate

# 2. Run the end-to-end extraction pipeline
python -m src.pipeline

# 3. Run deterministic evaluation on the baseline output
python -m evals.evaluate --input outputs/vestas_2025_risks.json

# 4. Run evaluation with LLM-as-a-Judge audit
python -m evals.evaluate --input outputs/vestas_2025_risks.json --llm-judge

# 5. Run the prompt-regression test demonstrating evaluator failure detection
python -m evals.run_regression_test
```
