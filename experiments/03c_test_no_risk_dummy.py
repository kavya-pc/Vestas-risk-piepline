"""Negative / hallucination test using dummy company text containing NO risks.

This script tests how the existing `SYSTEM_PROMPT` and `ReportRiskExtraction` schema
behave when fed benign, positive corporate overview text (plus a `+` opportunity
distractor) that contains zero disclosed risks.

Expected behavior: `risks` should be an empty list `[]`. If any risk is returned,
it indicates hallucination or over-extraction that needs prompt tightening.
"""

import json
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

# Ensure the project root is on `sys.path` so `from src.schema import ...` works.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schema import ReportRiskExtraction


OUTPUT_DIR = PROJECT_ROOT / "experiments" / "llm_outputs"
MODEL_NAME = "gpt-6-luna"

# Pricing per 1M tokens in USD for cost estimation.
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.50

# Exact same system prompt as `03a_test_image_extraction.py` and `03b_test_text_extraction.py`.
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

# Dummy annual-report excerpt containing general company info and positive opportunities,
# with NO disclosed risks of any kind.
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


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found. Check your .env file.")

    client = OpenAI()

    user_prompt = (
        f"Analyze the following extracted text page(s) from the corporate annual report. "
        f"Extract all qualifying risks according to the system rules, setting `model_name='{MODEL_NAME}'`.\n\n"
        f"{DUMMY_NO_RISK_TEXT}"
    )

    print(f"Running zero-risk hallucination test ({MODEL_NAME}, reasoning_effort='low')...")
    start_time = time.perf_counter()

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

    parsed.model_name = MODEL_NAME
    parsed.telemetry = {
        "test_type": "dummy_no_risk",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "estimated_cost_usd": round(estimated_cost_usd, 6),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "output_dummy_no_risk.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(parsed.model_dump(), f, indent=2, ensure_ascii=False)

    print(f"\nSaved output to: {output_path}")
    if len(parsed.risks) == 0:
        print("PASS: Extracted 0 risks (no hallucinations on risk-free dummy text!).")
    else:
        print(f"WARNING: Hallucinated/extracted {len(parsed.risks)} risk(s) from risk-free text:\n")
        for idx, risk in enumerate(parsed.risks, start=1):
            print(f"[{idx}] Page {risk.page} | Category: {risk.category} | Title: {risk.title}")
            print(f"    Reasoning:    {risk.reasoning}")
            print(f"    Source quote: {risk.source_quote}\n")

    print("\n--- Telemetry & Cost ---")
    print(f"Prompt tokens:     {prompt_tokens}")
    print(f"Completion tokens: {completion_tokens}")
    print(f"Elapsed time:      {elapsed_seconds:.2f}s")
    print(f"Estimated cost:    ${estimated_cost_usd:.6f}")


if __name__ == "__main__":
    main()
