"""Layout-aware PDF page router using built-in PyMuPDF primitives.

Why layout routing exists:
Corporate annual reports mix clean narrative pages with icon-coded visual tables.
On Vestas's ESRS Double Materiality pages (pp. 71-74), PyMuPDF text extraction
strips vector status icons such as `(↓)` Risk, `(↑)` Opportunity, and `(+)`/`(-)`
Impact markers. Conversely, rendering every narrative page to an image wastes tokens
and latency.

This module inspects each page's internal PDF primitives (characters, embedded raster
images, vector drawing paths, and text-block coordinates) without hardcoding page
numbers or section titles, and routes each page to either:
  - `VLM_PAGE_IMAGE`  -> 150 DPI PNG image for Vision LLM reading
  - `TEXT_EXTRACTION` -> cleaned selectable text with hyphenated wraps rejoined
"""

import base64
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal, Optional

import fitz  # PyMuPDF

RouteType = Literal["VLM_PAGE_IMAGE", "TEXT_EXTRACTION"]

# If a page has fewer than 100 selectable characters AND contains at least 1 raster
# bitmap, it is treated as a scanned/image-only page needing Vision OCR.
MIN_TEXT_CHARS_FOR_NON_SCAN = 100

# PyMuPDF's `get_drawings()` counts vector paths (lines, boxes, circles, icons).
# Narrative/text pages in this report have 5-28 paths, whereas ESRS icon matrices
# have 69-90 paths; >= 45 cleanly isolates icon/diagram-heavy pages.
HIGH_DENSITY_DRAWING_THRESHOLD = 45

# Vertical page margins (in PDF points; 72 pts = 1 inch, origin top-left) used to
# exclude running headers/footers when estimating column positions.
HEADER_CUTOFF_Y0 = 100
FOOTER_CUTOFF_Y0 = 760
COLUMN_BUCKET_WIDTH_PTS = 80


@dataclass(frozen=True)
class RoutedPage:
    """Layout metrics, routing decision, and extracted payload for one PDF page."""

    page_num: int
    route: RouteType
    reason: str
    text_chars: int
    image_count: int
    drawing_count: int
    distinct_columns: int
    text_content: str = ""
    image_b64: str = ""


def clean_extracted_text(raw_text: str) -> str:
    """Rejoin hyphenated line breaks while preserving normal in-line hyphenated terms.

    Example: `'green-\\nhouse'` becomes `'greenhouse'`, whereas `'short-term'` stays intact.
    """
    cleaned = re.sub(r"([A-Za-z0-9])-[ \t]*\n[ \t]*([A-Za-z0-9])", r"\1\2", raw_text)
    return cleaned.strip()


def inspect_page_layout(page: fitz.Page) -> dict[str, int]:
    """Measure selectable text, raster images, vector paths, and column buckets on a page.

    All signals come strictly from PyMuPDF's built-in page inspection APIs so routing
    generalizes across reports without hardcoded section titles or page numbers.
    """
    text_chars = len(page.get_text("text").strip())
    # `get_images(full=True)` detects embedded bitmaps (JPEG/PNG), not vector icons.
    image_count = len(page.get_images(full=True))
    # `get_drawings()` detects vector shapes/paths (table rules, shaded cards, icons).
    drawing_count = len(page.get_drawings())

    # Estimate horizontal column spread by bucketing body text blocks (`block_type == 0`).
    column_buckets: set[int] = set()
    for block in page.get_text("blocks"):
        x0, y0, _x1, _y1, _text, _block_no, block_type = block
        if block_type == 0 and HEADER_CUTOFF_Y0 <= y0 <= FOOTER_CUTOFF_Y0:
            column_buckets.add(round(x0 / COLUMN_BUCKET_WIDTH_PTS) * COLUMN_BUCKET_WIDTH_PTS)

    return {
        "text_chars": text_chars,
        "image_count": image_count,
        "drawing_count": drawing_count,
        "distinct_columns": len(column_buckets),
    }


def decide_route(metrics: dict[str, int]) -> tuple[RouteType, str]:
    """Choose `VLM_PAGE_IMAGE` or `TEXT_EXTRACTION` from measured layout metrics."""
    # Rule 1: Catch scanned/image-only pages with minimal selectable text.
    if metrics["text_chars"] < MIN_TEXT_CHARS_FOR_NON_SCAN and metrics["image_count"] > 0:
        return ("VLM_PAGE_IMAGE", "Scanned page with minimal selectable text")

    # Rule 2: Catch vector-dense tables/diagrams where raw text loses visual icon cues.
    if metrics["drawing_count"] >= HIGH_DENSITY_DRAWING_THRESHOLD:
        return (
            "VLM_PAGE_IMAGE",
            "High vector/icon density (icon-coded tables or diagrams)",
        )

    # Rule 3: Default to fast, lower-token cleaned text extraction.
    return ("TEXT_EXTRACTION", "Selectable text layout")


def route_pdf_pages(
    pdf_path: Path,
    pages: list[int],
    dpi: int = 150,
    force_route: Optional[RouteType] = None,
) -> list[RoutedPage]:
    """Inspect and prepare each requested 1-indexed page from `pdf_path`.

    Args:
        pdf_path: Path to the corporate annual report PDF.
        pages: 1-indexed page numbers to ingest.
        dpi: Resolution used when rasterizing `VLM_PAGE_IMAGE` pages to PNG.
        force_route: Optional override (`'TEXT_EXTRACTION'` or `'VLM_PAGE_IMAGE'`)
            used for ablation/regression experiments.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at '{pdf_path}'")

    doc = fitz.open(pdf_path)
    routed: list[RoutedPage] = []

    for page_num in pages:
        if page_num < 1 or page_num > len(doc):
            raise ValueError(f"Page {page_num} out of range (1..{len(doc)})")

        # PyMuPDF indexes pages from 0 (`doc[0]` is 1-indexed page 1).
        page = doc[page_num - 1]
        metrics = inspect_page_layout(page)

        if force_route is not None:
            route, reason = force_route, f"Forced route ({force_route})"
        else:
            route, reason = decide_route(metrics)

        if route == "VLM_PAGE_IMAGE":
            # Render the full page (text + vectors + raster images) to base64 PNG.
            pix = page.get_pixmap(dpi=dpi)
            image_b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
            text_content = ""
        else:
            image_b64 = ""
            text_content = clean_extracted_text(page.get_text("text"))

        routed.append(
            RoutedPage(
                page_num=page_num,
                route=route,
                reason=reason,
                text_chars=metrics["text_chars"],
                image_count=metrics["image_count"],
                drawing_count=metrics["drawing_count"],
                distinct_columns=metrics["distinct_columns"],
                text_content=text_content,
                image_b64=image_b64,
            )
        )

    return routed
