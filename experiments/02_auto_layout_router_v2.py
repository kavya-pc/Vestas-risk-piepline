"""Automatically route PDF pages to Vision LLM (PNG) or Direct Text extraction.

Why this script exists:
Corporate PDFs (like annual reports) mix simple narrative pages with complex
visual pages—such as scanned pages, vector-icon matrices, and multi-column
comparison tables. Extracting plain text from complex visual pages often scrambles
column order or loses meaning encoded in icons/charts.

Using PyMuPDF (`fitz`), this script inspects the internal objects of each page
(characters, embedded raster images, vector paths, and text-block coordinates)
to decide between two processing paths:
  - `VLM_PAGE_IMAGE`  -> render the page to a PNG so a Vision LLM can read it visually
  - `TEXT_EXTRACTION` -> extract and clean the page's selectable text directly
"""

import os
import re
import fitz  # PyMuPDF library


PDF_PATH = "data/VestasAnnualReport2025.pdf"

# 1-indexed page numbers (matching what you see in a PDF viewer) to test our router.
# PyMuPDF indexes pages from 0, so we convert `page_num - 1` when loading each page.
TARGET_PAGES = [50, 51, 71, 72, 73, 74, 85, 86, 87, 118]

PNG_OUTPUT_DIR = "experiments/rendered_pages"
TEXT_OUTPUT_DIR = "experiments/extracted_text"

# --- General layout thresholds (no hardcoded page numbers or titles) ---

# If a page has fewer than 100 selectable characters AND contains at least 1 raster
# image, it is almost certainly a scanned page or full-page image without OCR text.
MIN_TEXT_CHARS_FOR_NON_SCAN = 100

# PyMuPDF's `get_drawings()` counts individual vector shapes (lines, circles, boxes).
# Normal narrative pages usually have < 30 vector paths (a header rule or bullet).
# Pages with >= 45 paths typically contain icon-coded tables (+/- circles),
# charts, or diagrams where visual context matters.
HIGH_DENSITY_DRAWING_THRESHOLD = 45

# Pages with 3 or more distinct horizontal text columns usually represent dense
# matrices/cards (e.g. multi-column comparison tables) where plain text extraction
# can lose spatial alignment between columns.
MULTI_COLUMN_THRESHOLD = 3

# Vertical bounds (in PDF points; 72 pts = 1 inch, origin at top-left of the page)
# used to ignore running page headers near the top and footers/page numbers at the bottom.
HEADER_CUTOFF_Y0 = 100
FOOTER_CUTOFF_Y0 = 760

# Horizontal grid width (in PDF points) used to group slightly indented text blocks
# into the same column bucket when estimating `distinct_columns`.
COLUMN_BUCKET_WIDTH_PTS = 80


# Inspect a single page using only built-in PyMuPDF layout primitives.
def inspect_page_layout(page: fitz.Page) -> dict:
    """Measure text, raster image, vector drawing, and column signals on a page.

    Args:
        page: A `fitz.Page` object loaded from a PyMuPDF document.

    Returns:
        Dictionary with `text_chars`, `image_count`, `drawing_count`, and `distinct_columns`.
    """
    # Extract all selectable text on the page and trim leading/trailing whitespace.
    # Scanned pages without embedded OCR text will have ~0 characters here.
    text_chars = len(page.get_text("text").strip())

    # `get_images(full=True)` lists all embedded raster bitmaps (JPEG/PNG/TIFF) on
    # the page—such as photos or full-page scans. Vector icons do NOT appear here.
    image_count = len(page.get_images(full=True))

    # `get_drawings()` returns every vector path instruction on the page (lines,
    # shaded table boxes, +/- status circles, chart bars, and vector diagrams).
    drawing_count = len(page.get_drawings())

    # Collect unique horizontal starting positions (`x0`) across body text blocks
    # to estimate how many columns exist on the page.
    column_buckets: set[int] = set()

    # `get_text("blocks")` groups nearby text lines into rectangular blocks.
    # Each block is a 7-tuple: (x0, y0, x1, y1, text, block_no, block_type).
    # `block_type == 0` identifies text blocks (whereas `1` indicates an image block).
    for block in page.get_text("blocks"):
        x0, y0, _x1, _y1, _text, _block_no, block_type = block

        # Skip non-text blocks and ignore top/bottom running headers and footers.
        if block_type != 0 or y0 < HEADER_CUTOFF_Y0 or y0 > FOOTER_CUTOFF_Y0:
            continue

        # Round `x0` to the nearest 80-point bucket so minor left-margin offsets
        # (like bullet indents inside the same column) merge into one column.
        bucket = round(x0 / COLUMN_BUCKET_WIDTH_PTS) * COLUMN_BUCKET_WIDTH_PTS
        column_buckets.add(bucket)

    distinct_columns = len(column_buckets)

    return {
        "text_chars": text_chars,
        "image_count": image_count,
        "drawing_count": drawing_count,
        "distinct_columns": distinct_columns,
    }


# Decide the processing route and human-readable reason from measured layout metrics.
def decide_route(metrics: dict) -> tuple[str, str]:
    """Choose between `VLM_PAGE_IMAGE` and `TEXT_EXTRACTION` using general rules.

    Args:
        metrics: Dictionary returned by `inspect_page_layout()`.

    Returns:
        A `(route, reason)` tuple explaining which pipeline to use and why.
    """
    # Rule 1: Catch scanned/image-only pages before checking anything else.
    if metrics["text_chars"] < MIN_TEXT_CHARS_FOR_NON_SCAN and metrics["image_count"] > 0:
        return ("VLM_PAGE_IMAGE", "Scanned page with minimal selectable text")

    # Rule 2: Catch pages packed with vector shapes (icon-coded tables, charts, diagrams).
    if metrics["drawing_count"] >= HIGH_DENSITY_DRAWING_THRESHOLD:
        return (
            "VLM_PAGE_IMAGE",
            "High vector/icon density (e.g. icon-coded tables or diagrams)",
        )

    # Rule 3: Catch 3+ column matrix/card layouts where plain text order may lose structure.
    if metrics["distinct_columns"] >= MULTI_COLUMN_THRESHOLD:
        return ("VLM_PAGE_IMAGE", "Multi-column matrix layout (3+ columns)")

    # Rule 4: Everything else is simple 1- or 2-column narrative text safe for direct parsing.
    return ("TEXT_EXTRACTION", "Standard narrative text layout")


# Clean raw PDF text by rejoining words split across lines with a trailing hyphen.
def clean_extracted_text(raw_text: str) -> str:
    """Rejoin hyphenated line breaks (e.g., `electric-\\nity` -> `electricity`)."""
    # Match an alphanumeric character followed by a hyphen, optional spaces/tabs,
    # a newline, optional indentation, and the continuing alphanumeric character.
    # This preserves real in-line hyphens (like `short-term`) while fixing line wraps.
    cleaned = re.sub(r"([A-Za-z0-9])-[ \t]*\n[ \t]*([A-Za-z0-9])", r"\1\2", raw_text)
    return cleaned.strip() + "\n"


# Run layout inspection, routing, summary printing, and artifact saving over target pages.
def main() -> None:
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"Could not find PDF at '{PDF_PATH}'")

    os.makedirs(PNG_OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEXT_OUTPUT_DIR, exist_ok=True)

    # Open the PDF lazily; PyMuPDF reads page structures on demand.
    doc = fitz.open(PDF_PATH)

    header = (
        f"{'Page':>4}  {'Chars':>6}  {'Images':>6}  {'Drawings':>8}  "
        f"{'Cols':>4}  {'Route':<15}  Reason"
    )
    print(header)
    print("-" * len(header))

    # Inspect each scoped page, print its metrics + route, and write its output artifact.
    for page_num in TARGET_PAGES:
        page = doc[page_num - 1]
        metrics = inspect_page_layout(page)
        route, reason = decide_route(metrics)

        print(
            f"{page_num:>4}  "
            f"{metrics['text_chars']:>6}  "
            f"{metrics['image_count']:>6}  "
            f"{metrics['drawing_count']:>8}  "
            f"{metrics['distinct_columns']:>4}  "
            f"{route:<15}  "
            f"{reason}"
        )

        # Render visual/complex pages to 150 DPI PNGs for a Vision LLM;
        # extract and clean plain text for standard narrative pages.
        if route == "VLM_PAGE_IMAGE":
            pix = page.get_pixmap(dpi=150)
            png_path = os.path.join(PNG_OUTPUT_DIR, f"page_{page_num}.png")
            pix.save(png_path)
        else:
            cleaned_text = clean_extracted_text(page.get_text("text"))
            txt_path = os.path.join(TEXT_OUTPUT_DIR, f"page_{page_num}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(cleaned_text)


if __name__ == "__main__":
    main()
