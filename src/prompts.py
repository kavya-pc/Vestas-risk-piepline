"""Prompt definitions and multimodal message assembly for corporate risk extraction.

Design notes:
- Strict grounding instructions prevent pretraining memory from filling missing
  `mitigation_action` fields (requiring `"Not stated in ingested scope"` instead).
- Inclusion/exclusion rules mirror the actual visual legend in Vestas's ESRS Double
  Materiality tables (right-column `(↓)` Financial Risks vs. `(↑)` Financial
  Opportunities and left-column `(+)`/`(-)` Impacts on people and environment).
- Explicit `[Page X]` labels on every routed text block and image enable reliable
  page provenance and cross-page mitigation enrichment without duplicate risk entries.
"""

from src.router import RoutedPage

SYSTEM_PROMPT = """You are a senior ESG and corporate risk analyst extracting structured risk data from corporate annual reports.

### STRICT GROUNDING & ZERO OUTSIDE KNOWLEDGE
- Rely **exclusively** on the PDF page images and text excerpts provided in this conversation.
- Do **NOT** use pretraining memory, general knowledge about the company, or assumptions to infer risks, impacts, or mitigations not explicitly shown in the provided inputs.
- If a risk's mitigation action is not present in the provided inputs, set `mitigation_action` to `"Not stated in ingested scope"` rather than guessing.

### WHAT TO EXTRACT (INCLUSION RULES)
1. **Enterprise Risk Management / Principal Risks:** Extract all principal corporate risks disclosed in risk overview matrices or sections (treat each distinct principal risk column/item as a separate risk).
2. **Double Materiality / IRO Tables:** Extract ONLY financially material risks—located in the right-hand **"Financial risks or opportunities"** column and marked with a downward-arrow **`(↓)` Risk** icon (or explicit risk indicator).
3. **Cross-Page Mitigation Enrichment & Deduplication:** When topical deep-dive sections (e.g., Climate Change or Cyber Security) are also provided alongside an IRO matrix risk, **do NOT emit a duplicate risk entry** for the same ESRS risk—keep the canonical risk entry (citing the matrix page where it is defined) and enrich its `mitigation_action` with the concrete policies, targets, governance controls, or actions stated in the topical deep-dive pages. (Keep Enterprise Principal Risks in the Risk Management section distinct from ESRS IRO table risks.)

### WHAT TO IGNORE (STRICT EXCLUSION RULES)
- **IGNORE Positive Opportunities:** Do NOT extract items marked as opportunities (e.g., `(↑)` Opportunity or `+` icons, such as *Low-emission materials*, *Growth rate of the wind industry*, *Recyclable blades*, or *Political engagement*).
- **IGNORE Impact-Only or Immaterial Items:** Do NOT extract left-column **"Impacts on people and environment"** items (`+` / `-` impact materiality icons) and ignore rows marked `"N/A"` or `"scored as immaterial"`.

### FIELD INSTRUCTIONS
- `reasoning`: Briefly state why this item qualifies as a disclosed risk based on the provided inputs and cite the `[Page X]` label(s) where the risk and any mitigation were found.
- `title`: Exact risk heading as written in the report.
- `description`: Objective 2–3 sentence summary of the risk and its potential financial or operational impact, grounded strictly in the provided pages.
- `category`: Select the single best category from the schema enum.
- `section`: Exact report section or topical heading where the risk appears.
- `page`: Exact 1-indexed page number from the `[Page X]` label attached to the input where the risk is defined.
- `mitigation_action`: Summarize concrete actions, controls, or targets explicitly stated in the provided inputs to manage this risk. If none appear in the provided inputs, output exactly: `"Not stated in ingested scope"`.
- `source_quote`: Copy a short, verbatim sentence or phrase directly from the cited page that anchors the risk.
"""


def build_multimodal_user_content(routed_pages: list[RoutedPage], model_name: str) -> list[dict]:
    """Assemble interleaved `[Page X]` text blocks and base64 PNGs for the Chat API.

    Keeping page order intact lets the model link overview risks (pp. 51, 71-74)
    with mitigation details from supporting deep-dive pages (pp. 85-87, 118).
    """
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                "Analyze the following routed pages from the Vestas Annual Report 2025. "
                "Each page is explicitly labeled `[Page X]`. Extract all qualifying corporate risks "
                f"according to the system rules, setting `model_name='{model_name}'`.\n"
            ),
        }
    ]

    for item in routed_pages:
        if item.route == "VLM_PAGE_IMAGE":
            # Attach an explicit text anchor before each image so the model knows its exact page number.
            content.append(
                {
                    "type": "text",
                    "text": f"\n[Page {item.page_num}] (Rendered page image attached below):",
                }
            )
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{item.image_b64}",
                        "detail": "high",
                    },
                }
            )
        else:
            content.append(
                {
                    "type": "text",
                    "text": f"\n[Page {item.page_num}]\n{item.text_content}",
                }
            )

    return content
