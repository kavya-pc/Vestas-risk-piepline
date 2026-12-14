"""Single-page PDF-to-image risk extraction test using OpenAI Vision + Structured Outputs.

This script renders a single 1-indexed page from `data/VestasAnnualReport2025.pdf`
to a 150 DPI PNG image, encodes it as base64, and sends it to OpenAI's Vision-capable
structured output endpoint (`client.beta.chat.completions.parse`) using the Pydantic
schema defined in `src/schema.py` (`ReportRiskExtraction`).
"""

import base64
import json
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
import fitz  # PyMuPDF
from openai import OpenAI

# Ensure the project root is on `sys.path` so `from src.schema import ...` works
# whether you run `python experiments/03a_test_image_extraction.py` or `-m`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import ReportRiskExtraction


# --- Easy-to-edit test configuration ---
# Change TEST_PAGE to 51 (or any other 1-indexed page) to test another page.
TEST_PAGE = 72

PDF_PATH = PROJECT_ROOT / "data" / "VestasAnnualReport2025.pdf"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "llm_outputs"
MODEL_NAME = "gpt-6-luna"
RENDER_DPI = 150

# Pricing per 1M tokens in USD for cost estimation.
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.50

# Reusable system instructions for corporate risk extraction across target pages.
# SYSTEM_PROMPT = """You are a financial and sustainability risk analyst extracting disclosed corporate risks from the Vestas Wind Systems A/S 2025 Annual Report.

# INCLUSION RULES — extract ONLY disclosed risks that belong to these target scopes:
# 1. Main Enterprise / Principal Risks (pp. 50–51): Extract all explicitly disclosed principal/main corporate risks.
# 2. Double Materiality Matrix / ESRS Overview Tables (pp. 71–74): Extract ONLY items marked as "- Negative Risks" (minus/negative risk icon or risk column).
# 3. ESRS Impacts, Risks, and Opportunities (IRO) Tables (pp. 85–87, 118): Extract ONLY explicitly disclosed risks (items labeled as risk / negative risk / financial risk).

# STRICT EXCLUSION RULES — do NOT extract:
# - Positive opportunities marked with "+" (for example, "Recyclable blades" or other business/sustainability opportunities).
# - Left-column impact-only items (actual/potential impacts that are not classified as disclosed risks).
# - Rows or entries marked "N/A" or blank/non-applicable placeholders.
# - General narrative background, strategy slogans, or definitions that do not state a specific risk.

# FIELD INSTRUCTIONS:
# - `page`: Use the exact 1-indexed PDF page number shown in the user prompt / page being analyzed.
# - `category`: Choose the single best-fitting category from the allowed schema enum.
# - `section`: Copy the relevant section heading visible on the page.
# - `mitigation_action`: Extract the stated mitigation action(s) from the page; if no mitigation action is stated in the ingested page/scope, set this exact string: "Not stated in ingested scope".
# - `source_quote`: Copy a verbatim sentence or phrase directly from the page to ground the risk.
# - `reasoning`: Briefly explain (1–2 sentences) why this item is a disclosed risk (not an opportunity or impact-only item) and why the chosen category fits.
# """
SYSTEM_PROMPT = """You are a senior ESG and corporate risk analyst extracting structured risk data from corporate annual reports.

### STRICT GROUNDING & ZERO OUTSIDE KNOWLEDGE
- Rely **exclusively** on the PDF page images and text excerpts provided in this conversation.
- Do **NOT** use pretraining memory, general knowledge about the company, or assumptions to infer risks, impacts, or mitigations not explicitly shown in the provided inputs.
- If a field's information (such as a mitigation action) is not present in the provided inputs, output `"Not stated in ingested scope"` rather than guessing.

### WHAT TO EXTRACT (INCLUSION RULES)
1. **Enterprise Risk Management / Principal Risks:** Extract all principal corporate risks disclosed in risk overview matrices or sections (if presented in multi-column grids, treat each column as a distinct risk).
2. **Double Materiality / IRO Tables:** Extract ONLY financially material risks (typically located in the "Financial risks or opportunities" column and marked with a minus `-` or negative-risk indicator).
3. **Topical Deep-Dive Sections:** Extract any explicitly labeled financial or transition risks, and link policies, governance controls, targets, or concrete actions from topical sections to populate `mitigation_action` for matching risks.

### WHAT TO IGNORE (STRICT EXCLUSION RULES)
- **IGNORE Positive Opportunities:** Do NOT extract items marked as positive opportunities (e.g., `+` icons or opportunity labels).
- **IGNORE Impact-Only or Immaterial Items:** Do NOT extract items describing only societal/environmental impacts without financial risk materiality, and ignore rows marked `"N/A"` or `"scored as immaterial"`.

### FIELD INSTRUCTIONS
- `reasoning`: Briefly state why this item qualifies as a disclosed risk based on the provided inputs and cite the page label(s) where the risk and any mitigation were found.
- `title`: Exact risk heading as written in the report.
- `description`: Objective 2–3 sentence summary of the risk and its potential financial or operational impact, grounded strictly in the provided pages.
- `category`: Select the single best category from the schema enum.
- `section`: Exact report section or topical heading where the risk appears.
- `page`: Exact 1-indexed page number from the `[Page X]` label attached to the input where the risk is defined.
- `mitigation_action`: Summarize concrete actions, controls, or targets explicitly stated in the provided inputs to manage this risk. If none appear in the provided inputs, output exactly: `"Not stated in ingested scope"`.
- `source_quote`: Copy a short, verbatim sentence or phrase directly from the cited page that anchors the risk.
"""


def render_page_to_base64_png(pdf_path: Path, page_num: int, dpi: int = 150) -> str:
    """Render a 1-indexed PDF page to a base64-encoded PNG string."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at '{pdf_path}'")

    doc = fitz.open(pdf_path)
    if page_num < 1 or page_num > len(doc):
        raise ValueError(f"Page {page_num} out of range (1..{len(doc)})")

    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=dpi)
    png_bytes = pix.tobytes("png")
    return base64.b64encode(png_bytes).decode("utf-8")


def main() -> None:
    # Load environment variables (including OPENAI_API_KEY) from `.env` in project root.
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found. Check your .env file.")

    client = OpenAI()

    print(f"Rendering PDF page {TEST_PAGE} at {RENDER_DPI} DPI...")
    image_b64 = render_page_to_base64_png(PDF_PATH, TEST_PAGE, dpi=RENDER_DPI)

    user_prompt = (
        f"Analyze this image of 1-indexed PDF page {TEST_PAGE} from the "
        f"Vestas Annual Report 2025. Extract all qualifying risks according to "
        f"the system rules, setting `page={TEST_PAGE}` and `model_name='{MODEL_NAME}'`."
    )

    print(f"Calling OpenAI ({MODEL_NAME}, reasoning_effort='low')...")
    start_time = time.perf_counter()

    # Note: Reasoning models do not accept `temperature`; pass `reasoning_effort='low'` only.
    response = client.beta.chat.completions.parse(
        model=MODEL_NAME,
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        response_format=ReportRiskExtraction,
    )

    elapsed_seconds = time.perf_counter() - start_time

    message = response.choices[0].message
    if message.refusal:
        raise RuntimeError(f"Model refused request: {message.refusal}")

    parsed: ReportRiskExtraction = message.parsed
    if parsed is None:
        raise RuntimeError("No parsed structured output returned by OpenAI.")

    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    estimated_cost_usd = (
        (prompt_tokens / 1_000_000) * INPUT_COST_PER_1M
        + (completion_tokens / 1_000_000) * OUTPUT_COST_PER_1M
    )

    # Record run telemetry and ensure model_name matches the invoked model.
    parsed.model_name = MODEL_NAME
    parsed.telemetry = {
        "test_page": TEST_PAGE,
        "dpi": RENDER_DPI,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "estimated_cost_usd": round(estimated_cost_usd, 6),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"output_image_p{TEST_PAGE}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(parsed.model_dump(), f, indent=2, ensure_ascii=False)

    print(f"\nSaved structured extraction to: {output_path}")
    print(f"Extracted {len(parsed.risks)} risk(s) from page {TEST_PAGE}:\n")

    for idx, risk in enumerate(parsed.risks, start=1):
        print(f"[{idx}] Page {risk.page} | Category: {risk.category} | Title: {risk.title}")
        print(f"    Mitigation:   {risk.mitigation_action}")
        print(f"    Source quote: {risk.source_quote}\n")

    print("--- Telemetry & Cost ---")
    print(f"Prompt tokens:     {prompt_tokens}")
    print(f"Completion tokens: {completion_tokens}")
    print(f"Elapsed time:      {elapsed_seconds:.2f}s")
    print(f"Estimated cost:    ${estimated_cost_usd:.6f}")


if __name__ == "__main__":
    main()
