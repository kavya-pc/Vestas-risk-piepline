"""Structured OpenAI risk extraction over routed PDF pages.

Uses OpenAI's Pydantic structured output parser (`client.beta.chat.completions.parse`)
to guarantee every response conforms to `ReportRiskExtraction` before downstream
storage or evaluation.
"""

from datetime import datetime, timezone
import time

from openai import OpenAI

from src.prompts import SYSTEM_PROMPT, build_multimodal_user_content
from src.router import RoutedPage
from src.schema import ReportRiskExtraction

DEFAULT_MODEL = "gpt-6-luna"

# Reference pricing (USD per 1M tokens) used for telemetry cost estimation.
INPUT_COST_PER_1M = 0.10
OUTPUT_COST_PER_1M = 0.50


def extract_risks_from_routed_pages(
    client: OpenAI,
    routed_pages: list[RoutedPage],
    model_name: str = DEFAULT_MODEL,
    system_prompt: str = SYSTEM_PROMPT,
    reasoning_effort: str = "low",
) -> ReportRiskExtraction:
    """Invoke OpenAI structured output extraction and attach deterministic run telemetry.

    Args:
        client: Authenticated `OpenAI` client instance.
        routed_pages: Ordered list of `RoutedPage` payloads from `src.router`.
        model_name: OpenAI model identifier (reasoning model; `temperature` is omitted).
        system_prompt: System prompt controlling inclusion/exclusion and field grounding.
        reasoning_effort: Reasoning budget (`"low"`, `"medium"`, or `"high"`).
    """
    user_content = build_multimodal_user_content(routed_pages, model_name=model_name)

    start_time = time.perf_counter()
    # Reasoning models reject `temperature`, so we pass `reasoning_effort` instead.
    response = client.beta.chat.completions.parse(
        model=model_name,
        reasoning_effort=reasoning_effort,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        response_format=ReportRiskExtraction,
    )
    elapsed_seconds = time.perf_counter() - start_time

    message = response.choices[0].message
    if message.refusal:
        raise RuntimeError(f"Model refused extraction request: {message.refusal}")
    if message.parsed is None:
        raise RuntimeError("No structured output returned by OpenAI.")

    parsed: ReportRiskExtraction = message.parsed
    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    estimated_cost_usd = (
        (prompt_tokens / 1_000_000) * INPUT_COST_PER_1M
        + (completion_tokens / 1_000_000) * OUTPUT_COST_PER_1M
    )

    # Pin deterministic top-level report metadata in Python so strict-grounding rules
    # never cause the LLM to replace defaults with `"Not stated in ingested scope"`.
    parsed.company = "Vestas Wind Systems A/S"
    parsed.sector = "Renewable Energy"
    parsed.report_year = 2025
    parsed.pipeline_version = "v1.0"
    parsed.model_name = model_name
    parsed.extracted_at = datetime.now(timezone.utc).isoformat()
    parsed.telemetry = {
        "ingested_pages": [p.page_num for p in routed_pages],
        "vlm_pages": [p.page_num for p in routed_pages if p.route == "VLM_PAGE_IMAGE"],
        "text_pages": [p.page_num for p in routed_pages if p.route == "TEXT_EXTRACTION"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "estimated_cost_usd": round(estimated_cost_usd, 6),
    }
    return parsed
