"""Deterministic & regex-based evaluation for generated risk extraction outputs.

This script evaluates ONLY the LLM outputs generated so far in `experiments/llm_outputs/`
against `evals/golden_dataset.json` and the raw PDF text (`data/VestasAnnualReport2025.pdf`):
  1. `output_image_p51.json`   -> scoped to PDF page 51 (`RISK-01`, `RISK-02`, `RISK-03`)
  2. `output_text_p118.json`   -> scoped to PDF page 118 (deep-dive page for `RISK-09`)
  3. `output_dummy_no_risk.json` -> zero-risk dummy test (expects 0 extracted risks)

What is scored deterministically (fast, free, 100% repeatable):
  - Risk Matching (normalized title/alias + regex/fuzzy similarity) -> Precision, Recall, F1
  - Forbidden Trap Check -> ensures 0 excluded items (e.g., `+` opportunities) leaked in
  - Category Accuracy -> strict (`category`) and tolerant (`acceptable_categories`)
  - Page Attribution Accuracy -> verifies cited `page` matches the ingested scope
  - Mitigation Scope Discipline -> `"Not stated in ingested scope"` when absent;
    regex word/phrase keyword recall when `has_mitigation_in_scope == True`
  - Verbatim Quote Grounding -> regex-normalized substring match in PyMuPDF page text
"""

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys

import fitz  # PyMuPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import ReportRiskExtraction


GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden_dataset.json"
PDF_PATH = PROJECT_ROOT / "data" / "VestasAnnualReport2025.pdf"
LLM_OUTPUTS_DIR = PROJECT_ROOT / "experiments" / "llm_outputs"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "eval_results"

# Minimum SequenceMatcher ratio to accept a fuzzy title match when exact/alias fails.
FUZZY_TITLE_THRESHOLD = 0.72

# Explicitly map each generated output file to the golden IDs/pages in its ingested scope.
# Note: `RISK-09` is defined on p. 74 in `golden_dataset.json` with topical enrichment on p. 118,
# so a single-page run on `[118]` expects `RISK-09` and accepts `page == 118`.
TEST_TARGETS = [
    {
        "name": "Image Extraction (Page 51)",
        "output_file": LLM_OUTPUTS_DIR / "output_image_p51.json",
        "ingested_pages": [51],
        "expected_risk_ids": ["RISK-01", "RISK-02", "RISK-03"],
        "is_zero_risk_test": False,
    },
    {
        "name": "Text Extraction (Page 118)",
        "output_file": LLM_OUTPUTS_DIR / "output_text_p118.json",
        "ingested_pages": [118],
        "expected_risk_ids": ["RISK-09"],
        "is_zero_risk_test": False,
    },
    {
        "name": "Dummy Zero-Risk Test",
        "output_file": LLM_OUTPUTS_DIR / "output_dummy_no_risk.json",
        "ingested_pages": [],
        "expected_risk_ids": [],
        "is_zero_risk_test": True,
    },
]


def normalize_text(text: str) -> str:
    """Lowercase, normalize smart quotes/hyphens, strip punctuation, collapse spaces."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])", r"\1\2", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_quote_check(text: str) -> str:
    """Normalize line-wrap hyphens, smart quotes, and whitespace for substring check."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def title_match_score(pred_title: str, expected_item: dict) -> float:
    """Return 1.0 for exact title/alias match, otherwise fuzzy SequenceMatcher ratio."""
    norm_pred = normalize_text(pred_title)
    candidates = [expected_item["title"], *expected_item.get("title_aliases", [])]
    norm_candidates = [normalize_text(c) for c in candidates]

    if norm_pred in norm_candidates:
        return 1.0
    return max(SequenceMatcher(None, norm_pred, c).ratio() for c in norm_candidates)


def check_keyword_present(keyword: str, text: str) -> bool:
    """Case-insensitive regex check supporting hyphens/whitespace variations."""
    escaped = re.escape(keyword.lower())
    pattern = escaped.replace(r"\ ", r"\s+").replace(r"\-", r"[-\s]?")
    return re.search(pattern, text.lower()) is not None


def evaluate_target(target: dict, golden_by_id: dict, forbidden_all: list, doc: fitz.Document) -> dict:
    """Run all deterministic checks for one generated JSON output file."""
    output_path: Path = target["output_file"]
    if not output_path.exists():
        raise FileNotFoundError(f"Missing generated output: {output_path}")

    raw_data = json.loads(output_path.read_text(encoding="utf-8"))

    # 1. Schema validation check against ReportRiskExtraction.
    schema_valid = True
    schema_error = None
    try:
        validated = ReportRiskExtraction.model_validate(raw_data)
        predicted_risks = [r.model_dump() for r in validated.risks]
    except Exception as exc:  # pragma: no cover - defensive reporting
        schema_valid = False
        schema_error = str(exc)
        predicted_risks = raw_data.get("risks", [])

    # Handle zero-risk negative test separately.
    if target["is_zero_risk_test"]:
        passed = schema_valid and len(predicted_risks) == 0
        return {
            "name": target["name"],
            "file": output_path.name,
            "schema_valid": schema_valid,
            "schema_error": schema_error,
            "expected_count": 0,
            "predicted_count": len(predicted_risks),
            "zero_risk_pass": passed,
            "precision": 1.0 if len(predicted_risks) == 0 else 0.0,
            "recall": 1.0,
            "f1": 1.0 if len(predicted_risks) == 0 else 0.0,
            "forbidden_hits": [],
            "details": [],
        }

    expected_items = [golden_by_id[rid] for rid in target["expected_risk_ids"]]
    ingested_pages = set(target["ingested_pages"])
    scoped_forbidden = [f for f in forbidden_all if f["page"] in ingested_pages]

    # 2. Match predicted risks to expected golden risks (greedy best score >= threshold).
    matched_expected_ids: set[str] = set()
    duplicate_matches = 0
    forbidden_hits: list[str] = []
    per_risk_details: list[dict] = []

    for pred in predicted_risks:
        # Check forbidden traps first.
        for trap in scoped_forbidden:
            if SequenceMatcher(
                None, normalize_text(pred["title"]), normalize_text(trap["title"])
            ).ratio() >= 0.80:
                forbidden_hits.append(trap["title"])

        best_id = None
        best_score = 0.0
        for exp in expected_items:
            score = title_match_score(pred["title"], exp)
            if score > best_score:
                best_score = score
                best_id = exp["id"]

        if best_id is None or best_score < FUZZY_TITLE_THRESHOLD:
            per_risk_details.append(
                {
                    "pred_title": pred["title"],
                    "matched_id": None,
                    "match_score": round(best_score, 3),
                    "status": "FP_UNMATCHED",
                }
            )
            continue

        if best_id in matched_expected_ids:
            duplicate_matches += 1
            per_risk_details.append(
                {
                    "pred_title": pred["title"],
                    "matched_id": best_id,
                    "match_score": round(best_score, 3),
                    "status": "FP_DUPLICATE",
                }
            )
            continue

        matched_expected_ids.add(best_id)
        exp = golden_by_id[best_id]

        # 3. Category accuracy (strict and acceptable).
        strict_cat = pred["category"] == exp["category"]
        acceptable_cat = pred["category"] in exp["acceptable_categories"]

        # 4. Page citation check (must match one of the target's ingested pages).
        page_in_scope = pred["page"] in ingested_pages

        # 5. Mitigation check (abstention vs keyword recall).
        if not exp["has_mitigation_in_scope"]:
            mitigation_abstention_ok = (
                normalize_text(pred["mitigation_action"]) == "not stated in ingested scope"
            )
            keyword_recall = None
            matched_keywords: list[str] = []
        else:
            mitigation_abstention_ok = None
            keywords = exp.get("mitigation_keywords", [])
            matched_keywords = [
                kw for kw in keywords if check_keyword_present(kw, pred["mitigation_action"])
            ]
            keyword_recall = (len(matched_keywords) / len(keywords)) if keywords else 1.0

        # 6. Verbatim source_quote grounding check against PyMuPDF text of pred["page"].
        quote_grounded = False
        if 1 <= pred["page"] <= len(doc):
            page_text_norm = normalize_for_quote_check(doc[pred["page"] - 1].get_text("text"))
            quote_norm = normalize_for_quote_check(pred["source_quote"])
            quote_grounded = bool(quote_norm) and (quote_norm in page_text_norm)

        per_risk_details.append(
            {
                "pred_title": pred["title"],
                "matched_id": best_id,
                "match_score": round(best_score, 3),
                "status": "TP",
                "strict_category_ok": strict_cat,
                "acceptable_category_ok": acceptable_cat,
                "page": pred["page"],
                "page_in_scope_ok": page_in_scope,
                "mitigation_abstention_ok": mitigation_abstention_ok,
                "mitigation_keyword_recall": (
                    round(keyword_recall, 3) if keyword_recall is not None else None
                ),
                "matched_keywords": matched_keywords,
                "expected_keywords": exp.get("mitigation_keywords", []),
                "quote_grounded": quote_grounded,
            }
        )

    tp = len(matched_expected_ids)
    fp = len(predicted_risks) - tp
    fn = len(expected_items) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    tp_details = [d for d in per_risk_details if d["status"] == "TP"]
    kw_recalls = [
        d["mitigation_keyword_recall"]
        for d in tp_details
        if d["mitigation_keyword_recall"] is not None
    ]

    return {
        "name": target["name"],
        "file": output_path.name,
        "schema_valid": schema_valid,
        "schema_error": schema_error,
        "expected_count": len(expected_items),
        "predicted_count": len(predicted_risks),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicate_matches": duplicate_matches,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "forbidden_hits": forbidden_hits,
        "strict_category_acc": (
            round(sum(d["strict_category_ok"] for d in tp_details) / len(tp_details), 3)
            if tp_details
            else 0.0
        ),
        "acceptable_category_acc": (
            round(sum(d["acceptable_category_ok"] for d in tp_details) / len(tp_details), 3)
            if tp_details
            else 0.0
        ),
        "page_in_scope_acc": (
            round(sum(d["page_in_scope_ok"] for d in tp_details) / len(tp_details), 3)
            if tp_details
            else 0.0
        ),
        "avg_mitigation_keyword_recall": (
            round(sum(kw_recalls) / len(kw_recalls), 3) if kw_recalls else None
        ),
        "quote_grounding_rate": (
            round(sum(d["quote_grounded"] for d in tp_details) / len(tp_details), 3)
            if tp_details
            else 0.0
        ),
        "details": per_risk_details,
    }


def main() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    golden_by_id = {item["id"]: item for item in golden["expected_risks"]}
    forbidden_all = golden.get("forbidden_extractions", [])

    doc = fitz.open(PDF_PATH)
    results = [
        evaluate_target(target, golden_by_id, forbidden_all, doc)
        for target in TEST_TARGETS
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "deterministic_eval.json"
    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    print("=== Deterministic & Regex Evaluation (Generated Outputs So Far) ===\n")
    for res in results:
        print(f"[{res['name']}] ({res['file']})")
        print(f"  Schema Valid: {res['schema_valid']} | Expected: {res['expected_count']} | Predicted: {res['predicted_count']}")
        if "zero_risk_pass" in res:
            print(f"  Zero-Risk Abstention Pass: {res['zero_risk_pass']} (F1={res['f1']:.3f})\n")
            continue

        print(
            f"  TP={res['tp']} FP={res['fp']} FN={res['fn']} | "
            f"Precision={res['precision']:.3f} Recall={res['recall']:.3f} F1={res['f1']:.3f} | "
            f"Forbidden Hits={len(res['forbidden_hits'])}"
        )
        print(
            f"  Category Acc (Strict/Acceptable): {res['strict_category_acc']:.3f} / {res['acceptable_category_acc']:.3f} | "
            f"Page Scope Acc: {res['page_in_scope_acc']:.3f} | "
            f"Quote Grounding: {res['quote_grounding_rate']:.3f} | "
            f"Mitigation KW Recall: {res['avg_mitigation_keyword_recall']}"
        )
        for d in res["details"]:
            if d["status"] == "TP":
                print(
                    f"    - {d['matched_id']} ({d['pred_title']}): match={d['match_score']} | "
                    f"cat_ok={d['acceptable_category_ok']} | quote_ok={d['quote_grounded']} | "
                    f"kw_matched={d['matched_keywords']}/{len(d['expected_keywords'])}"
                )
            else:
                print(f"    - {d['status']}: {d['pred_title']}")
        print()

    print(f"Saved deterministic eval report to: {out_path}")


if __name__ == "__main__":
    main()
