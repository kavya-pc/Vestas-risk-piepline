"""End-to-end evaluator (deterministic metrics + optional LLM-as-a-Judge) for `evals/golden_dataset.json`.

Evaluates a generated `ReportRiskExtraction` JSON file across two layers:
  1. Deterministic Layer (fast, zero-cost, 100% reproducible):
     - Schema validation (`ReportRiskExtraction`)
     - Item-level risk alignment via title/alias/fuzzy matching -> Precision, Recall, F1
     - Forbidden trap leakage check against `forbidden_extractions` (`+` opportunities, impacts)
     - Category accuracy (strict and `acceptable_categories`) & exact page citation accuracy
     - Mitigation abstention accuracy (`"Not stated in ingested scope"` when absent) &
       keyword recall when `has_mitigation_in_scope == True`
     - Verbatim `source_quote` grounding verified directly against PyMuPDF PDF page text
  2. LLM-as-a-Judge Layer (`--llm-judge`):
     - Audits groundedness, fairness/objectivity, and cross-page mitigation enrichment

Usage:
  python -m evals.evaluate --input outputs/vestas_2025_risks.json
  python -m evals.evaluate --input outputs/vestas_2025_risks.json --llm-judge
"""

import argparse
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
from typing import List

from dotenv import load_dotenv
import fitz  # PyMuPDF
from openai import OpenAI
from pydantic import BaseModel, Field

from src.schema import ReportRiskExtraction

GOLDEN_PATH = Path("evals/golden_dataset.json")
PDF_PATH = Path("data/VestasAnnualReport2025.pdf")

# Minimum SequenceMatcher ratio to match a predicted title to a golden risk when
# exact/alias normalization does not match directly.
FUZZY_THRESHOLD = 0.72
JUDGE_MODEL = "gpt-6-luna"


def normalize_text(text: str) -> str:
    """Normalize quotes, line-wrap hyphens, punctuation, and whitespace for title matching."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])", r"\1\2", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def normalize_quote(text: str) -> str:
    """Preserve punctuation while normalizing smart quotes, hyphens, and whitespace."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def title_match_score(pred_title: str, expected_item: dict) -> float:
    """Return 1.0 on exact normalized title/alias match, else best SequenceMatcher ratio."""
    norm_pred = normalize_text(pred_title)
    candidates = [expected_item["title"], *expected_item.get("title_aliases", [])]
    norm_candidates = [normalize_text(c) for c in candidates]
    if norm_pred in norm_candidates:
        return 1.0
    return max(SequenceMatcher(None, norm_pred, c).ratio() for c in norm_candidates)


def keyword_present(keyword: str, text: str) -> bool:
    """Case-insensitive regex check allowing whitespace/hyphen variations in keywords."""
    escaped = re.escape(keyword.lower()).replace(r"\ ", r"\s+").replace(r"\-", r"[-\s]?")
    return re.search(escaped, text.lower()) is not None


def run_deterministic_eval(input_path: Path, golden_path: Path = GOLDEN_PATH, pdf_path: Path = PDF_PATH) -> dict:
    """Compute Precision, Recall, F1, Forbidden Traps, Abstention, KW Recall, and Quote Grounding."""
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    expected_items = golden["expected_risks"]
    golden_by_id = {item["id"]: item for item in expected_items}
    forbidden_items = golden.get("forbidden_extractions", [])

    # Validate output conforms strictly to the Pydantic contract before scoring.
    raw_data = json.loads(input_path.read_text(encoding="utf-8"))
    validated = ReportRiskExtraction.model_validate(raw_data)
    predicted_risks = [r.model_dump() for r in validated.risks]

    doc = fitz.open(pdf_path)

    matched_ids: set[str] = set()
    forbidden_hits: list[str] = []
    fp_details: list[dict] = []
    tp_details: list[dict] = []

    for pred in predicted_risks:
        # Check whether the predicted risk corresponds to a known excluded/trap item.
        for trap in forbidden_items:
            if SequenceMatcher(None, normalize_text(pred["title"]), normalize_text(trap["title"])).ratio() >= 0.80:
                forbidden_hits.append(trap["title"])

        # Find the highest-scoring golden risk match by title/alias similarity.
        best_id, best_score = None, 0.0
        for exp in expected_items:
            score = title_match_score(pred["title"], exp)
            if score > best_score:
                best_score, best_id = score, exp["id"]

        if best_id is None or best_score < FUZZY_THRESHOLD:
            fp_details.append({"title": pred["title"], "page": pred["page"], "reason": "FP_UNMATCHED"})
            continue

        # Penalize duplicate extractions if two output entries map to the same golden risk.
        if best_id in matched_ids:
            fp_details.append({"title": pred["title"], "page": pred["page"], "reason": f"FP_DUPLICATE:{best_id}"})
            continue

        matched_ids.add(best_id)
        exp = golden_by_id[best_id]

        strict_cat = pred["category"] == exp["category"]
        acceptable_cat = pred["category"] in exp["acceptable_categories"]
        exact_page = pred["page"] == exp["page"]

        # Verify mitigation discipline: exact abstention when absent, keyword recall when present.
        if not exp["has_mitigation_in_scope"]:
            abstention_ok = normalize_text(pred["mitigation_action"]) == "not stated in ingested scope"
            kw_recall = None
        else:
            abstention_ok = None
            kws = exp.get("mitigation_keywords", [])
            hits = [k for k in kws if keyword_present(k, pred["mitigation_action"])]
            kw_recall = (len(hits) / len(kws)) if kws else 1.0

        # Verify that the cited `source_quote` exists verbatim on the cited PDF page.
        quote_ok = False
        if 1 <= pred["page"] <= len(doc):
            page_norm = normalize_quote(doc[pred["page"] - 1].get_text("text"))
            quote_norm = normalize_quote(pred["source_quote"])
            quote_ok = bool(quote_norm) and (quote_norm in page_norm)

        tp_details.append(
            {
                "id": best_id,
                "pred_title": pred["title"],
                "pred_page": pred["page"],
                "expected_page": exp["page"],
                "exact_page_ok": exact_page,
                "strict_category_ok": strict_cat,
                "acceptable_category_ok": acceptable_cat,
                "abstention_ok": abstention_ok,
                "kw_recall": round(kw_recall, 3) if kw_recall is not None else None,
                "quote_ok": quote_ok,
            }
        )

    tp = len(tp_details)
    fp = len(predicted_risks) - tp
    fn = len(expected_items) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    abstentions = [d["abstention_ok"] for d in tp_details if d["abstention_ok"] is not None]
    kw_recalls = [d["kw_recall"] for d in tp_details if d["kw_recall"] is not None]
    missed_ids = [exp["id"] for exp in expected_items if exp["id"] not in matched_ids]

    return {
        "input_file": str(input_path),
        "expected_count": len(expected_items),
        "predicted_count": len(predicted_risks),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "forbidden_hits": forbidden_hits,
        "missed_ids": missed_ids,
        "strict_category_acc": round(sum(d["strict_category_ok"] for d in tp_details) / tp, 3) if tp else 0.0,
        "acceptable_category_acc": round(sum(d["acceptable_category_ok"] for d in tp_details) / tp, 3) if tp else 0.0,
        "exact_page_acc": round(sum(d["exact_page_ok"] for d in tp_details) / tp, 3) if tp else 0.0,
        "abstention_acc": round(sum(abstentions) / len(abstentions), 3) if abstentions else None,
        "avg_mitigation_kw_recall": round(sum(kw_recalls) / len(kw_recalls), 3) if kw_recalls else None,
        "quote_grounding_rate": round(sum(d["quote_ok"] for d in tp_details) / tp, 3) if tp else 0.0,
        "tp_details": tp_details,
        "fp_details": fp_details,
    }


class FullReportJudgment(BaseModel):
    """Structured output returned by the optional LLM-as-a-Judge audit."""

    groundedness_score: int = Field(..., description="1-5 score for strict grounding in provided report context.")
    fairness_score: int = Field(..., description="1-5 score for neutral, balanced fidelity without exaggeration.")
    mitigation_enrichment_score: int = Field(..., description="1-5 score for cross-page mitigation linkage (pp.85-87, p.118).")
    hallucinations_found: List[str]
    notes: str
    overall_pass: bool


def run_llm_judge(input_path: Path, golden_path: Path = GOLDEN_PATH) -> dict:
    """Invoke an LLM Judge to audit semantic groundedness, fairness, and enrichment."""
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found in .env")

    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    generated = json.loads(input_path.read_text(encoding="utf-8"))

    prompt = (
        "Audit the GENERATED OUTPUT JSON against the GOLDEN REFERENCE.\n"
        "Score groundedness (1-5), fairness/neutrality (1-5), cross-page mitigation enrichment (1-5), "
        "and list any hallucinations or scope violations.\n\n"
        f"GOLDEN REFERENCE:\n{json.dumps(golden, indent=2)}\n\n"
        f"GENERATED OUTPUT:\n{json.dumps(generated, indent=2)}"
    )
    client = OpenAI()
    resp = client.beta.chat.completions.parse(
        model=JUDGE_MODEL,
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": "You are an impartial risk-extraction evaluation judge."},
            {"role": "user", "content": prompt},
        ],
        response_format=FullReportJudgment,
    )
    return resp.choices[0].message.parsed.model_dump()


def main() -> None:
    """CLI entrypoint for evaluating a generated risk extraction JSON file."""
    parser = argparse.ArgumentParser(description="Evaluate extracted risk JSON against golden dataset.")
    parser.add_argument("--input", type=Path, required=True, help="Path to extracted JSON file.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save eval JSON report.")
    parser.add_argument("--llm-judge", action="store_true", help="Also run LLM-as-a-Judge audit.")
    args = parser.parse_args()

    det = run_deterministic_eval(args.input)
    report: dict = {"deterministic": det}

    print(f"=== Evaluation Report: {args.input} ===")
    print(
        f"Expected={det['expected_count']} Predicted={det['predicted_count']} | "
        f"TP={det['tp']} FP={det['fp']} FN={det['fn']} | "
        f"P={det['precision']:.3f} R={det['recall']:.3f} F1={det['f1']:.3f}"
    )
    print(
        f"Forbidden Hits={det['forbidden_hits']} | Missed={det['missed_ids']}\n"
        f"Category (Strict/Acceptable)={det['strict_category_acc']:.3f}/{det['acceptable_category_acc']:.3f} | "
        f"Exact Page={det['exact_page_acc']:.3f} | Abstention={det['abstention_acc']} | "
        f"Mitigation KW={det['avg_mitigation_kw_recall']} | Quote Grounding={det['quote_grounding_rate']:.3f}"
    )
    if det["fp_details"]:
        print("False Positives:")
        for fp in det["fp_details"]:
            print(f"  - p.{fp['page']} {fp['title']} ({fp['reason']})")

    if args.llm_judge:
        judge = run_llm_judge(args.input)
        report["llm_judge"] = judge
        print(
            f"\nLLM Judge -> PASS={judge['overall_pass']} | Groundedness={judge['groundedness_score']}/5 | "
            f"Fairness={judge['fairness_score']}/5 | Enrichment={judge['mitigation_enrichment_score']}/5"
        )
        print(f"Judge Notes: {judge['notes']}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to: {args.output}")


if __name__ == "__main__":
    main()
