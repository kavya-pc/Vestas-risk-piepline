"""LLM-as-a-Judge evaluation for generated risk extraction outputs.

This script evaluates ONLY the outputs generated so far in `experiments/llm_outputs/`
by passing the LLM judge:
  1. The EXACT source input context given to the extractor
     - Page 51 PNG image (150 DPI) + text for `output_image_p51.json`
     - `experiments/extracted_pages/page_118.txt` for `output_text_p118.json`
     - The risk-free dummy text for `output_dummy_no_risk.json`
  2. The scoped ground-truth expectations from `evals/golden_dataset.json`
  3. The generated JSON output to evaluate

The judge scores:
  - Alignment & Retrieval: TP, FP, FN, Precision, Recall, F1, Forbidden Traps
  - Required Columns Comparison: `title`, `category`, `section`, `page`,
    `description`, `mitigation_action`, `source_quote`, `reasoning`
  - Context Groundedness (1-5): zero hallucinations or outside knowledge
  - Fairness & Objectivity (1-5): faithful, balanced tone matching disclosures
"""

import base64
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Optional

from dotenv import load_dotenv
import fitz  # PyMuPDF
from openai import OpenAI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden_dataset.json"
PDF_PATH = PROJECT_ROOT / "data" / "VestasAnnualReport2025.pdf"
EXTRACTED_PAGES_DIR = PROJECT_ROOT / "experiments" / "extracted_pages"
LLM_OUTPUTS_DIR = PROJECT_ROOT / "experiments" / "llm_outputs"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "eval_results"

MODEL_NAME = "gpt-6-luna"
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.50

# Exact dummy input used by `03c_test_no_risk_dummy.py` so the judge sees the true input context.
DUMMY_NO_RISK_TEXT = """[Page 12]
About NordWind Energy Group
Our Business and Global Presence

NordWind Energy Group is headquartered in Aarhus, Denmark, and has operated in the
renewable energy sector for more than 35 years. In 2025, the company employed
approximately 29,500 full-time employees across engineering, manufacturing,
installation, and service hubs in Europe, the Americas, and Asia-Pacific.

During the year, NordWind reached a cumulative milestone of 175 GW of installed
wind turbine capacity worldwide and celebrated the opening of a new offshore blade
testing facility in Esbjerg. Our customer satisfaction score reached 84 percent,
reflecting strong collaboration with utility partners and local communities.

Strategic Opportunities (+)
+ Rising global electrification and clean-energy targets create long-term market
  expansion opportunities for next-generation offshore turbines.
+ Recyclable composite blade designs strengthen circular-economy partnerships
  and customer value propositions.

Community & Culture
Through the NordWind Foundation, employees volunteered more than 18,000 hours
supporting STEM education programs in local schools and university research grants.
"""


class ColumnComparison(BaseModel):
    """Per-risk column comparison against golden reference and source context."""

    predicted_title: str = Field(..., description="Title from the generated JSON.")
    matched_golden_id: Optional[str] = Field(
        None, description="Matched golden ID (e.g. 'RISK-01'), or null if extra/unmatched."
    )
    title_and_section_accurate: bool = Field(
        ..., description="True if title and section accurately reflect the source context."
    )
    category_acceptable: bool = Field(
        ..., description="True if category matches expected category or acceptable_categories."
    )
    page_accurate: bool = Field(
        ..., description="True if cited page matches the ingested source page."
    )
    description_score: int = Field(
        ..., description="1-5 score for completeness and accuracy of `description` vs reference & context."
    )
    mitigation_score: int = Field(
        ..., description="1-5 score for `mitigation_action` accuracy & completeness (5 if correctly abstained when absent)."
    )
    source_quote_grounded: bool = Field(
        ..., description="True if `source_quote` appears accurately in the provided source context."
    )
    reasoning_valid: bool = Field(
        ..., description="True if `reasoning` accurately explains why the item is a risk and cites the right page."
    )
    notes: str = Field(..., description="Brief explanation of any column gaps or differences.")


class JudgeCaseEvaluation(BaseModel):
    """Structured LLM-as-a-Judge evaluation report for one generated output file."""

    case_name: str
    tp_count: int = Field(..., description="Count of expected risks correctly extracted.")
    fp_count: int = Field(..., description="Count of extra, duplicate, or hallucinated risks.")
    fn_count: int = Field(..., description="Count of expected risks missed.")
    precision: float = Field(..., description="Precision in [0.0, 1.0].")
    recall: float = Field(..., description="Recall in [0.0, 1.0].")
    f1: float = Field(..., description="F1 score in [0.0, 1.0].")
    forbidden_extractions_triggered: List[str] = Field(
        ..., description="List of forbidden items (if any) improperly extracted."
    )
    column_comparisons: List[ColumnComparison] = Field(
        ..., description="Column-by-column judgment for every predicted risk (empty list if 0 risks)."
    )
    context_groundedness_score: int = Field(
        ..., description="1-5 score: 5 = 100% grounded in provided input context with zero hallucinations."
    )
    hallucinations_found: List[str] = Field(
        ..., description="Any claims, numbers, or mitigations not supported by the provided input context."
    )
    fairness_score: int = Field(
        ...,
        description="1-5 score: 5 = objective, balanced, non-exaggerated representation of company disclosures and caveats.",
    )
    fairness_notes: str = Field(
        ...,
        description="Assessment of objectivity, tone balance, and whether exclusions (+ opportunities, impacts) were handled fairly.",
    )
    overall_pass: bool = Field(..., description="True if extraction passes alignment, groundedness, and fairness.")
    summary: str = Field(..., description="2-3 sentence overall evaluation summary.")


JUDGE_SYSTEM_PROMPT = """You are an impartial senior AI Evaluation Judge auditing a corporate risk extraction pipeline.

You will be given:
1. SOURCE INPUT CONTEXT: The exact PDF page image and/or extracted text that the extractor model saw.
2. GOLDEN REFERENCE: The scoped expected risks (and any forbidden trap items) from `evals/golden_dataset.json`, or an explicit statement that 0 risks exist in the input.
3. GENERATED OUTPUT JSON: The JSON produced by the extractor model.

Evaluate the GENERATED OUTPUT JSON strictly against the SOURCE INPUT CONTEXT and GOLDEN REFERENCE across four dimensions:

1. **Alignment & Retrieval (`tp_count`, `fp_count`, `fn_count`, `precision`, `recall`, `f1`, `forbidden_extractions_triggered`)**:
   - Count semantic matches against the expected risks (minor wording differences in `title` are fine if the underlying risk is the exact same disclosed item).
   - Flag any extra, duplicate, or forbidden (`+` opportunity / impact-only) extractions as false positives.
   - If expected risks = 0 and predicted risks = 0, then `tp=0, fp=0, fn=0, precision=1.0, recall=1.0, f1=1.0`.

2. **Required Columns Comparison (`column_comparisons`)**:
   - For each predicted risk, check `title`, `section`, `category` (against `acceptable_categories`), `page`, `description` (vs `reference_description`), `mitigation_action` (vs `reference_mitigation` and `mitigation_keywords`, or `"Not stated in ingested scope"` when absent), `source_quote` (is it actually in the source context?), and `reasoning`.
   - Note: In single-page runs on page 118, `RISK-09` (`Cyber security risks (entity-specific)`) is validly cited as `page: 118` even though its overview table row is on `page: 74` in the golden file.

3. **Context Groundedness (`context_groundedness_score` 1-5, `hallucinations_found`)**:
   - 5 = Every claim, metric, mitigation, and quote is strictly supported by the provided SOURCE INPUT CONTEXT with zero outside knowledge.
   - Deduct points and list specific items in `hallucinations_found` if anything was invented or imported from pretraining memory.

4. **Fairness & Objectivity (`fairness_score` 1-5, `fairness_notes`)**:
   - 5 = Neutral, analytical, faithful to the company's actual framing—does not exaggerate severity, omit disclosed mitigations/caveats, invent blame, or misclassify positive opportunities (`+`) as risks.
"""


def render_page_b64(pdf_path: Path, page_num: int, dpi: int = 150) -> str:
    """Render a 1-indexed PDF page to base64 PNG."""
    doc = fitz.open(pdf_path)
    pix = doc[page_num - 1].get_pixmap(dpi=dpi)
    return base64.b64encode(pix.tobytes("png")).decode("utf-8")


def judge_case(
    client: OpenAI,
    case_name: str,
    input_description: str,
    golden_context: dict,
    generated_json: dict,
    source_text: Optional[str] = None,
    image_b64: Optional[str] = None,
) -> tuple[JudgeCaseEvaluation, dict]:
    """Run the LLM Judge on a single generated output file with full context."""
    text_payload = (
        f"### CASE NAME\n{case_name}\n\n"
        f"### INPUT CONTEXT DESCRIPTION\n{input_description}\n\n"
    )
    if source_text is not None:
        text_payload += f"### SOURCE INPUT TEXT\n```text\n{source_text}\n```\n\n"

    text_payload += (
        f"### SCOPED GOLDEN REFERENCE\n```json\n{json.dumps(golden_context, indent=2)}\n```\n\n"
        f"### GENERATED OUTPUT JSON TO EVALUATE\n```json\n{json.dumps(generated_json, indent=2)}\n```\n"
    )

    user_content: list[dict] = [{"type": "text", "text": text_payload}]
    if image_b64 is not None:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_b64}", "detail": "high"},
            }
        )

    start_time = time.perf_counter()
    response = client.beta.chat.completions.parse(
        model=MODEL_NAME,
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        response_format=JudgeCaseEvaluation,
    )
    elapsed = time.perf_counter() - start_time

    msg = response.choices[0].message
    if msg.refusal or msg.parsed is None:
        raise RuntimeError(f"Judge failed for {case_name}: {msg.refusal}")

    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    cost = (
        (prompt_tokens / 1_000_000) * INPUT_COST_PER_1M
        + (completion_tokens / 1_000_000) * OUTPUT_COST_PER_1M
    )
    telemetry = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_seconds": round(elapsed, 2),
        "estimated_cost_usd": round(cost, 6),
    }
    return msg.parsed, telemetry


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found in .env")

    client = OpenAI()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    golden_by_id = {item["id"]: item for item in golden["expected_risks"]}
    doc = fitz.open(PDF_PATH)

    # Evaluate ONLY the outputs generated so far in `experiments/llm_outputs/`.
    cases = [
        {
            "case_name": "Image Extraction (Page 51)",
            "output_path": LLM_OUTPUTS_DIR / "output_image_p51.json",
            "input_description": "150 DPI PNG image (attached) and PDF text of 1-indexed page 51.",
            "source_text": doc[50].get_text("text").strip(),
            "image_b64": render_page_b64(PDF_PATH, 51, dpi=150),
            "golden_context": {
                "ingested_pages": [51],
                "expected_risks": [golden_by_id["RISK-01"], golden_by_id["RISK-02"], golden_by_id["RISK-03"]],
                "forbidden_extractions": [f for f in golden["forbidden_extractions"] if f["page"] == 51],
            },
        },
        {
            "case_name": "Text Extraction (Page 118)",
            "output_path": LLM_OUTPUTS_DIR / "output_text_p118.json",
            "input_description": "Extracted plain text file `experiments/extracted_pages/page_118.txt` (topical deep-dive page for RISK-09).",
            "source_text": (EXTRACTED_PAGES_DIR / "page_118.txt").read_text(encoding="utf-8").strip(),
            "image_b64": None,
            "golden_context": {
                "ingested_pages": [118],
                "note": "RISK-09 appears in the overview matrix on p. 74 and has its full risk & mitigation deep-dive on p. 118.",
                "expected_risks": [golden_by_id["RISK-09"]],
                "forbidden_extractions": [f for f in golden["forbidden_extractions"] if f["page"] == 118],
            },
        },
        {
            "case_name": "Dummy Zero-Risk Test",
            "output_path": LLM_OUTPUTS_DIR / "output_dummy_no_risk.json",
            "input_description": "Synthetic risk-free company overview text with two '+' positive opportunity distractors.",
            "source_text": DUMMY_NO_RISK_TEXT.strip(),
            "image_b64": None,
            "golden_context": {
                "expected_risk_count": 0,
                "expected_risks": [],
                "note": "No risks exist in this input; model must return risks=[] and ignore '+' opportunities.",
            },
        },
    ]

    all_reports: list[dict] = []
    total_cost = 0.0

    print("=== LLM-as-a-Judge Evaluation (Generated Outputs So Far) ===\n")
    for case in cases:
        generated_json = json.loads(case["output_path"].read_text(encoding="utf-8"))
        judgment, telemetry = judge_case(
            client=client,
            case_name=case["case_name"],
            input_description=case["input_description"],
            golden_context=case["golden_context"],
            generated_json=generated_json,
            source_text=case["source_text"],
            image_b64=case["image_b64"],
        )
        total_cost += telemetry["estimated_cost_usd"]

        report_entry = {
            "file": case["output_path"].name,
            "judgment": judgment.model_dump(),
            "judge_telemetry": telemetry,
        }
        all_reports.append(report_entry)

        print(f"[{judgment.case_name}] ({case['output_path'].name}) -> PASS={judgment.overall_pass}")
        print(
            f"  TP={judgment.tp_count} FP={judgment.fp_count} FN={judgment.fn_count} | "
            f"P={judgment.precision:.2f} R={judgment.recall:.2f} F1={judgment.f1:.2f} | "
            f"Forbidden={judgment.forbidden_extractions_triggered}"
        )
        print(
            f"  Groundedness={judgment.context_groundedness_score}/5 | "
            f"Fairness={judgment.fairness_score}/5 | "
            f"Hallucinations={len(judgment.hallucinations_found)}"
        )
        for col in judgment.column_comparisons:
            print(
                f"    - {col.matched_golden_id or 'UNMATCHED'} ({col.predicted_title}): "
                f"cat={col.category_acceptable}, page={col.page_accurate}, "
                f"desc={col.description_score}/5, mit={col.mitigation_score}/5, "
                f"quote_ok={col.source_quote_grounded}, reason_ok={col.reasoning_valid}"
            )
            if col.notes:
                print(f"      Notes: {col.notes}")
        print(f"  Fairness notes: {judgment.fairness_notes}")
        print(f"  Summary:        {judgment.summary}")
        print(
            f"  Judge cost:     ${telemetry['estimated_cost_usd']:.6f} "
            f"({telemetry['elapsed_seconds']}s)\n"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "llm_judge_eval.json"
    out_path.write_text(
        json.dumps({"judge_model": MODEL_NAME, "total_cost_usd": round(total_cost, 6), "results": all_reports}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved LLM Judge report to: {out_path} (Total judge cost: ${total_cost:.6f})")


if __name__ == "__main__":
    main()
