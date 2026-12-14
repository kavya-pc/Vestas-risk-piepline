from datetime import datetime, timezone
from typing import Dict, List, Literal
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

RiskCategory = Literal[
    "financial",
    "operational",
    "regulatory",
    "market",
    "climate",
    "cyber",
    "supply_chain",
    "health_safety",
    "governance_compliance",
]


class ExtractedRisk(BaseModel):
    """Structured representation of a single disclosed corporate risk."""

    reasoning: str = Field(
        ...,
        description="1-2 sentence explanation of why this is a disclosed risk (not an opportunity) and why this category applies.",
    )
    title: str = Field(..., description="Short, clear title of the risk.")
    description: str = Field(
        ...,
        description="2-3 sentence summary of the risk and its potential impact on the company.",
    )
    category: RiskCategory = Field(
        ...,
        description="Standardized risk category from the allowed taxonomy.",
    )
    section: str = Field(
        ...,
        description="Section heading in the report where the risk was found.",
    )
    page: int = Field(
        ...,
        ge=1,
        description="1-indexed PDF page number where the risk was found.",
    )
    mitigation_action: str = Field(
        ...,
        description="Stated mitigation action(s) from the report, or 'Not stated in ingested scope' if not disclosed in target pages.",
    )
    source_quote: str = Field(
        ...,
        description="Verbatim sentence or phrase copied directly from the cited PDF page to verify grounding.",
    )


class ReportRiskExtraction(BaseModel):
    """Top-level structured output for a single annual report."""

    company: str = "Vestas Wind Systems A/S"
    sector: str = "Renewable Energy"
    report_year: int = 2025
    pipeline_version: str = "v1.0"
    model_name: str
    extracted_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    # Excluded from the LLM JSON schema because OpenAI strict mode forbids open-ended
    # Dict[str, object] (`additionalProperties: True`); populated in Python post-call.
    telemetry: SkipJsonSchema[Dict[str, object]] = Field(default_factory=dict)
    risks: List[ExtractedRisk]