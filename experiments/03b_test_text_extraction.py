"""Text-input risk extraction test using OpenAI Structured Outputs.

This script reads previously extracted plain-text page files from
`experiments/extracted_pages/page_<num>.txt`, wraps each page with an explicit
`[Page <num>]` header, and sends them to OpenAI (`gpt-6-luna`, `reasoning_effort='low'`)
using the same `SYSTEM_PROMPT` and `ReportRiskExtraction` schema as `03a_test_image_extraction.py`.
"""

import json
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

# Ensure the project root is on `sys.path` so `from src.schema import ...` works
# whether you run `python experiments/03b_test_text_extraction.py` or `-m`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import ReportRiskExtraction


# --- Easy-to-edit test configuration ---
# Change TEXT_PAGES to [85, 86, 87] (or any extracted page list) to test multiple pages together.
TEXT_PAGES = [118]

EXTRACTED_PAGES_DIR = PROJECT_ROOT / "experiments" / "extracted_pages"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "llm_outputs"
MODEL_NAME = "gpt-6-luna"

# Pricing per 1M tokens in USD for cost estimation.
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.50

# Exact same reusable system prompt used in `03a_test_image_extraction.py`.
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


def load_extracted_text_pages(pages: list[int], input_dir: Path) -> str:
    """Load `page_<num>.txt` files and label each section with `[Page <num>]`."""
    sections: list[str] = []
    for page_num in pages:
        txt_path = input_dir / f"page_{page_num}.txt"
        if not txt_path.exists():
            raise FileNotFoundError(
                f"Extracted text file not found at '{txt_path}'. "
                f"Run `03_extract_text_and_tables.py` first or check page number."
            )
        text_content = txt_path.read_text(encoding="utf-8").strip()
        sections.append(f"[Page {page_num}]\n{text_content}")

    return "\n\n---\n\n".join(sections)


def main() -> None:
    # Load environment variables (including OPENAI_API_KEY) from `.env` in project root.
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found. Check your .env file.")

    client = OpenAI()

    print(f"Loading extracted text for page(s) {TEXT_PAGES} from {EXTRACTED_PAGES_DIR}...")
    combined_pages_text = load_extracted_text_pages(TEXT_PAGES, EXTRACTED_PAGES_DIR)

    user_prompt = (
        f"Analyze the following extracted text page(s) from the Vestas Annual Report 2025. "
        f"Extract all qualifying risks according to the system rules, setting `model_name='{MODEL_NAME}'`.\n\n"
        f"{combined_pages_text}"
    )

    print(f"Calling OpenAI ({MODEL_NAME}, reasoning_effort='low')...")
    start_time = time.perf_counter()

    # Note: Reasoning models do not accept `temperature`; pass `reasoning_effort='low'` only.
    response = client.beta.chat.completions.parse(
        model=MODEL_NAME,
        reasoning_effort="low",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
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
        "text_pages": TEXT_PAGES,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "estimated_cost_usd": round(estimated_cost_usd, 6),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    page_tag = "_".join(str(p) for p in TEXT_PAGES)
    output_path = OUTPUT_DIR / f"output_text_p{page_tag}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(parsed.model_dump(), f, indent=2, ensure_ascii=False)

    print(f"\nSaved structured extraction to: {output_path}")
    print(f"Extracted {len(parsed.risks)} risk(s) from page(s) {TEXT_PAGES}:\n")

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
