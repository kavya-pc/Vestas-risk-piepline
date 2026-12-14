"""CLI entrypoint for the Vestas 2025 Structured Risk Intelligence pipeline.

Orchestrates the three-stage V1 pipeline:
  1. Layout Routing (`src.router`): Inspect scoped PDF pages with PyMuPDF and route
     icon-dense pages to 150 DPI PNGs and narrative/text pages to cleaned text.
  2. Multimodal Extraction (`src.extractor`): Extract structured `ReportRiskExtraction`
     records grounded in `[Page X]` inputs with cross-page mitigation enrichment.
  3. Serialization: Save validated JSON and print per-page routing + cost telemetry.

Example:
  python -m src.pipeline
  python -m src.pipeline --force-route TEXT_EXTRACTION --output outputs/regression_broken_parser.json
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from src.extractor import DEFAULT_MODEL, extract_risks_from_routed_pages
from src.router import RouteType, route_pdf_pages

DEFAULT_PDF_PATH = Path("data/VestasAnnualReport2025.pdf")

# Target V1 scope: ERM (pp. 50-51), Double Materiality IROs (pp. 71-74),
# Climate Change mitigation deep dive (pp. 85-87), and Cyber Security (p. 118).
DEFAULT_PAGES = [50, 51, 71, 72, 73, 74, 85, 86, 87, 118]
DEFAULT_OUTPUT_PATH = Path("outputs/vestas_2025_risks.json")


def run_pipeline(
    pdf_path: Path = DEFAULT_PDF_PATH,
    pages: list[int] = DEFAULT_PAGES,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    model_name: str = DEFAULT_MODEL,
    dpi: int = 150,
    force_route: Optional[RouteType] = None,
) -> Path:
    """Run layout routing, multimodal extraction, and JSON serialization end-to-end.

    Args:
        pdf_path: Path to the corporate annual report PDF to ingest.
        pages: Ordered list of 1-indexed PDF page numbers in the target scope.
        output_path: Destination file path for the validated `ReportRiskExtraction` JSON.
        model_name: OpenAI model identifier passed to `extract_risks_from_routed_pages()`.
        dpi: Rasterization resolution for pages routed to `VLM_PAGE_IMAGE`.
        force_route: Optional routing override (`'VLM_PAGE_IMAGE'` or `'TEXT_EXTRACTION'`)
            to run ablation or parser-regression experiments.

    Returns:
        The `Path` where the serialized extraction JSON was written.
    """
    # Load `OPENAI_API_KEY` from `.env` in the repository root before initializing OpenAI().
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY not found. Check your .env file.")

    # Step 1: Inspect each page's PyMuPDF layout signals and prepare text or PNG payloads.
    routed_pages = route_pdf_pages(
        pdf_path=pdf_path,
        pages=pages,
        dpi=dpi,
        force_route=force_route,
    )

    # Display per-page routing decisions so reviewers can audit why Vision vs. Text was chosen.
    print("=== Layout Routing Summary ===")
    print(f"{'Page':>4}  {'Chars':>6}  {'Drawings':>8}  {'Route':<15}  Reason")
    print("-" * 72)
    for item in routed_pages:
        print(
            f"{item.page_num:>4}  {item.text_chars:>6}  {item.drawing_count:>8}  "
            f"{item.route:<15}  {item.reason}"
        )

    # Step 2: Send the interleaved `[Page X]` text blocks and PNG images to OpenAI.
    client = OpenAI()
    print(f"\nExtracting risks across {len(routed_pages)} routed pages using {model_name}...")
    result = extract_risks_from_routed_pages(
        client=client,
        routed_pages=routed_pages,
        model_name=model_name,
    )

    # Step 3: Ensure parent directory exists and serialize the Pydantic model to JSON.
    # `ensure_ascii=False` preserves typographic quotes/symbols (e.g., `Vestas’`) for verbatim quotes.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Print a concise risk inventory and run cost/latency telemetry for quick inspection.
    print(f"\nSaved {len(result.risks)} extracted risk(s) to: {output_path}")
    for idx, risk in enumerate(result.risks, start=1):
        print(f"  [{idx}] p.{risk.page} | {risk.category:<21} | {risk.title}")

    t = result.telemetry
    print(
        f"\nTelemetry: {t['prompt_tokens']} prompt + {t['completion_tokens']} completion tokens | "
        f"{t['elapsed_seconds']}s | ${t['estimated_cost_usd']:.6f}"
    )
    return output_path


def parse_args() -> argparse.Namespace:
    """Define and parse CLI flags for running or ablating the extraction pipeline.

    Returns:
        Parsed `argparse.Namespace` containing `pdf`, `pages`, `output`, `model`,
        `dpi`, and `force_route`.
    """
    parser = argparse.ArgumentParser(description="Run the Structured Risk Intelligence pipeline.")

    # Source PDF and 1-indexed page subset to ingest.
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH, help="Path to PDF report.")
    parser.add_argument("--pages", type=int, nargs="+", default=DEFAULT_PAGES, help="1-indexed pages to process.")

    # Output destination and LLM / image-rendering parameters.
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON path.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="OpenAI model name.")
    parser.add_argument("--dpi", type=int, default=150, help="DPI for VLM-routed page images.")

    # Optional override to bypass automatic layout routing for regression/ablation tests.
    parser.add_argument(
        "--force-route",
        choices=["VLM_PAGE_IMAGE", "TEXT_EXTRACTION"],
        default=None,
        help="Optional override for layout routing (useful for ablation/regression testing).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # Parse CLI arguments and execute the pipeline with the requested configuration.
    args = parse_args()
    run_pipeline(
        pdf_path=args.pdf,
        pages=args.pages,
        output_path=args.output,
        model_name=args.model,
        dpi=args.dpi,
        force_route=args.force_route,
    )
