"""Inspect PDF page layout features and route pages using PyMuPDF built-ins.

PyMuPDF (imported as `fitz`) reads the internal structure of a PDF page:
1. Text strings & bounding boxes (characters positioned in PDF points; 72 pts = 1 inch)
2. Raster images (embedded bitmaps like JPEG/PNG photos or full-page scans)
3. Vector drawings (mathematical paths: lines, curves, rectangles, table borders, icons, charts)

Because PDFs separate text, raster images, and vector paths into distinct objects,
we can inspect counts and coordinates to decide whether a page can be parsed as plain
text or should be rendered to an image and sent to a Vision LLM (VLM).
"""

from collections import Counter
import os
import fitz  # PyMuPDF library


PDF_PATH = "data/VestasAnnualReport2025.pdf"

# Page numbers in this list are 1-indexed (human-readable page numbers in a PDF viewer).
# PyMuPDF itself uses 0-indexed page numbers (`doc[0]` is page 1), so we subtract 1 later.
TARGET_PAGES = [50, 51, 71, 72, 73, 74, 85, 86, 87, 118]
OUTPUT_DIR = "experiments/rendered_pages"


def analyze_page_features(page: fitz.Page) -> dict[str, int]:
    """Extract built-in PyMuPDF layout features from a single PDF page.

    Args:
        page: A PyMuPDF `fitz.Page` object representing one page of the document.

    Returns:
        A dictionary of numeric layout signals used by `route_page()`.
    """
    # 1. Raster images (`get_images(full=True)`):
    # Counts embedded bitmap images (JPEG, PNG, TIFF, etc.) referenced on this page,
    # regardless of whether they are full-page scans, photos, or small logos inside a table.
    # Note: Vector icons/charts/table borders are NOT included here; those are "drawings".
    # Passing `full=True` returns complete metadata tuples (xref, mask, width, height, etc.).
    image_count = len(page.get_images(full=True))

    # 2. Vector drawings (`get_drawings()`):
    # Returns a list of vector drawing paths on the page (lines, rectangles, curves,
    # filled shapes, table gridlines, vector icons, and chart bars/lines).
    # Each call returns a list of dicts describing stroke/fill colors, bounding rects, etc.
    drawings = page.get_drawings()
    drawing_count = len(drawings)

    # 3. Drawing clusters (`cluster_drawings()`):
    # Groups nearby or overlapping vector paths into larger bounding boxes.
    # For example, a single vector icon made of 15 tiny paths may merge into 1 cluster,
    # whereas 15 spread-out shapes stay as multiple clusters.
    # Guarded with `if drawings else 0` in case a page has no vector drawings at all.
    drawing_clusters = len(page.cluster_drawings()) if drawings else 0

    # 4. Raw extracted text length (`get_text("text")`):
    # Extracts all selectable text on the page as a single plain string.
    # `.strip()` removes leading/trailing whitespace so blank/scanned pages have ~0 chars.
    text_char_count = len(page.get_text("text").strip())

    # 5. Column estimation via text blocks (`get_text("blocks")`):
    # PyMuPDF groups nearby lines of text into rectangular "blocks".
    # Each item in `get_text("blocks")` is a 7-element tuple:
    #   (x0, y0, x1, y1, text_content, block_no, block_type)
    # where:
    #   - (x0, y0) is the top-left corner of the block in PDF points (origin top-left)
    #   - (x1, y1) is the bottom-right corner
    #   - block_type == 0 means a text block (block_type == 1 means an image block)
    #
    # We filter `y0 > 120` (points from top edge) to skip running page headers/titles,
    # then round each block's left edge `x0` to the nearest 80-point bucket so minor
    # indentation differences inside the same column collapse into one bucket.
    # Requiring at least 2 text blocks in a bucket filters out isolated one-off labels.
    x0_buckets: Counter[int] = Counter()
    for block in page.get_text("blocks"):
        x0, y0, _x1, _y1, _text, _block_no, block_type = block
        if block_type == 0 and y0 > 120:
            bucket = round(x0 / 80) * 80
            x0_buckets[bucket] += 1

    distinct_columns = sum(1 for count in x0_buckets.values() if count >= 2)

    return {
        "image_count": image_count,
        "drawing_count": drawing_count,
        "drawing_clusters": drawing_clusters,
        "text_char_count": text_char_count,
        "distinct_columns": distinct_columns,
    }


def route_page(features: dict[str, int]) -> str:
    """Decide how to parse a page based purely on its layout signals.

    Rules are evaluated from most visually complex / least text-accessible to simplest:
    1. Scanned / image-only page: almost no selectable text (< 100 chars) + >= 1 raster image.
    2. Vector-heavy visual page: >= 45 vector paths (diagrams, charts, icon grids, complex graphics).
    3. Multi-column layout: >= 2 distinct horizontal text columns (needs layout-aware text extraction).
    4. Standard text: simple single-column flow that plain text extraction handles cleanly.
    """
    if features["text_char_count"] < 100 and features["image_count"] > 0:
        return "VLM_PAGE_IMAGE"
    if features["drawing_count"] >= 45:
        return "VLM_PAGE_IMAGE"
    if features["distinct_columns"] >= 2:
        return "COLUMN_TEXT"
    return "STANDARD_TEXT"


def main() -> None:
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at '{PDF_PATH}'")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Open the PDF file lazily (PyMuPDF loads pages on demand).
    doc = fitz.open(PDF_PATH)

    header = (
        f"{'Page':>4}  {'Images':>6}  {'Drawings':>8}  {'Clusters':>8}  "
        f"{'Cols':>4}  {'Chars':>6}  Route"
    )
    print(header)
    print("-" * len(header))

    for page_num in TARGET_PAGES:
        # Convert 1-indexed page number to 0-indexed PyMuPDF page index.
        page = doc[page_num - 1]
        features = analyze_page_features(page)
        route = route_page(features)

        print(
            f"{page_num:>4}  "
            f"{features['image_count']:>6}  "
            f"{features['drawing_count']:>8}  "
            f"{features['drawing_clusters']:>8}  "
            f"{features['distinct_columns']:>4}  "
            f"{features['text_char_count']:>6}  "
            f"{route}"
        )

        # If the page is routed to a Vision LLM, rasterize the entire PDF page
        # (text + vectors + images combined) into a PNG at 150 DPI.
        if route == "VLM_PAGE_IMAGE":
            pix = page.get_pixmap(dpi=150)
            out_path = os.path.join(OUTPUT_DIR, f"page_{page_num}.png")
            pix.save(out_path)


if __name__ == "__main__":
    main()
