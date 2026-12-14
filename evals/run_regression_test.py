"""Realistic failure-mode regression test for `evals/evaluate.py`.

Why this test exists:
Evaluators must be proven to catch real regressions. Here we simulate a realistic
prompt regression—removing the ESRS `(↓)`/`(↑)` exclusion rules and the strict
`"Not stated in ingested scope"` abstention instruction—while keeping the exact same
PDF routing, schema, and model.

Expected outcome:
`evals/evaluate.py` immediately flags severe precision degradation (over-extracting
impact-only/narrative items) and a collapse in `Abstention Accuracy` (inventing
outside-knowledge mitigations).
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from evals.evaluate import run_deterministic_eval
from src.extractor import extract_risks_from_routed_pages
from src.pipeline import DEFAULT_PAGES, DEFAULT_PDF_PATH
from src.router import route_pdf_pages

# Deliberately weakened prompt missing exclusion rules and abstention guardrails.
NAIVE_PROMPT_REGRESSION = """You are a sustainability analyst extracting all risks, negative impacts, and potential financial issues from corporate annual reports.
Extract every item mentioned in the provided pages, including items in the "Impacts on people and environment" and "Financial risks or opportunities" tables.
Always provide a helpful mitigation action for every extracted risk based on standard industry practice if not explicitly written on the page.
"""


def main() -> None:
    """Run the weakened prompt on the standard routed pages and score with `evaluate.py`."""
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found in .env")

    # Keep the exact same layout routing and pages as the production baseline.
    routed = route_pdf_pages(DEFAULT_PDF_PATH, DEFAULT_PAGES, dpi=150)
    client = OpenAI()

    result = extract_risks_from_routed_pages(
        client=client,
        routed_pages=routed,
        system_prompt=NAIVE_PROMPT_REGRESSION,
    )

    out_json = Path("outputs/regression_naive_prompt.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")

    # Score the degraded extraction against `evals/golden_dataset.json`.
    eval_report = run_deterministic_eval(out_json)
    eval_out = Path("evals/results_regression_naive_prompt.json")
    eval_out.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    print("=== Realistic Regression Run (Naive Prompt Without Exclusion/Abstention Rules) ===")
    print(
        f"Expected={eval_report['expected_count']} Predicted={eval_report['predicted_count']} | "
        f"TP={eval_report['tp']} FP={eval_report['fp']} FN={eval_report['fn']} | "
        f"Precision={eval_report['precision']:.3f} Recall={eval_report['recall']:.3f} F1={eval_report['f1']:.3f}"
    )
    print(f"Forbidden Traps Leaked: {eval_report['forbidden_hits']}")
    print(f"Abstention Accuracy:    {eval_report['abstention_acc']} (expected 1.000)")
    print(f"Saved regression report to: {eval_out}")


if __name__ == "__main__":
    main()
