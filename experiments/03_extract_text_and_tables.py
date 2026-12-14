"""Verify how PyMuPDF extracts text and tables from non-VLM pages.

This script runs the same layout router as `02_auto_layout_router.py` over the
target pages, skips pages routed to `VLM_PAGE_IMAGE` (which will be parsed by a
Vision LLM), and extracts text + tables for every remaining page so you can
inspect the output quality.

For each non-VLM page, two files are written to `experiments/extracted_pages/`:
1. `page_<num>.txt`         -> raw plain text from `page.get_text("text")`
2. `page_<num>_inspect.md`  -> detailed verification view with:
                              - PyMuPDF `find_tables()` results
                              - text blocks with `(x0, y0)` coordinates so you can
                                verify column reading order
"""

from collections import Counter
import os
import fitz  # PyMuPDF


PDF_PATH = "data/VestasAnnualReport2025.pdf"
TARGET_PAGES = [50, 51, 71, 72, 73, 74, 85, 86, 87, 118]  # 1-indexed
OUTPUT_DIR = "experiments/extracted_pages"


def analyze_page_features(page: fitz.Page) -> dict[str, int]:
    """Extract built-in PyMuPDF layout features from a single PDF page."""
    image_count = len(page.get_images(full=True))
    drawings = page.get_drawings()
    drawing_count = len(drawings)
    drawing_clusters = len(page.cluster_drawings()) if drawings else 0
    text_char_count = len(page.get_text("text").strip())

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
    """Classify a page using the same general rules as `02_auto_layout_router.py`."""
    if features["text_char_count"] < 100 and features["image_count"] > 0:
        return "VLM_PAGE_IMAGE"
    if features["drawing_count"] >= 45:
        return "VLM_PAGE_IMAGE"
    if features["distinct_columns"] >= 2:
        return "COLUMN_TEXT"
    return "STANDARD_TEXT"


def extract_page_content(page: fitz.Page, page_num: int, route: str) -> dict:
    """Extract raw text, coordinate-tagged text blocks, and tables for one page."""
    # 1. Plain text in PyMuPDF's default reading order.
    plain_text = page.get_text("text")

    # 2. Text blocks with bounding boxes `(x0, y0, x1, y1, text, block_no, block_type)`.
    # Filtering `block_type == 0` keeps text blocks and ignores image placeholders.
    text_blocks = [
        block for block in page.get_text("blocks") if block[6] == 0
    ]

    # 3. Built-in table detector (`find_tables()`).
    # By default, PyMuPDF looks for drawn horizontal/vertical gridlines.
    # Note: Borderless tables (aligned only by whitespace or background shading)
    # often return 0 tables here and instead appear inside `text_blocks`.
    table_finder = page.find_tables()
    detected_tables = table_finder.tables

    # Save raw plain text file for quick reading.
    txt_path = os.path.join(OUTPUT_DIR, f"page_{page_num}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(plain_text)

    # Save detailed inspection report (tables + coordinate-tagged blocks).
    md_path = os.path.join(OUTPUT_DIR, f"page_{page_num}_inspect.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Page {page_num} Extraction Verification (`{route}`)\n\n")
        f.write(f"- Characters (`get_text('text')`): {len(plain_text.strip())}\n")
        f.write(f"- Text blocks (`get_text('blocks')`): {len(text_blocks)}\n")
        f.write(f"- Tables detected (`find_tables()`): {len(detected_tables)}\n\n")

        f.write("## 1. Detected Tables (`page.find_tables()`)\n\n")
        if not detected_tables:
            f.write(
                "_No bordered tables detected by default `page.find_tables()`. "
                "Any tabular/card content on this page is borderless and appears "
                "in the text blocks below._\n\n"
            )
        else:
            for idx, table in enumerate(detected_tables, start=1):
                f.write(f"### Table {idx} (bbox: {tuple(round(v, 1) for v in table.bbox)})\n\n")
                f.write(table.to_markdown())
                f.write("\n\n")

        f.write("## 2. Text Blocks in Extraction Order (`page.get_text('blocks')`)\n\n")
        f.write(
            "Each block shows its `(x0, y0)` top-left coordinates in PDF points "
            "so you can verify how columns and borderless tables were read.\n\n"
        )
        for idx, block in enumerate(text_blocks, start=1):
            x0, y0, x1, y1, text, _block_no, _block_type = block
            cleaned = text.strip()
            f.write(
                f"### Block {idx} — `x0={x0:.1f}, y0={y0:.1f}, x1={x1:.1f}, y1={y1:.1f}`\n"
            )
            f.write("```text\n")
            f.write(cleaned)
            f.write("\n```\n\n")

    return {
        "chars": len(plain_text.strip()),
        "blocks": len(text_blocks),
        "tables": len(detected_tables),
        "txt_path": txt_path,
        "md_path": md_path,
    }


def main() -> None:
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found at '{PDF_PATH}'")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    doc = fitz.open(PDF_PATH)

    header = (
        f"{'Page':>4}  {'Route':<15}  {'Action':<18}  "
        f"{'Chars':>6}  {'Blocks':>6}  {'Tables':>6}"
    )
    print(header)
    print("-" * len(header))

    for page_num in TARGET_PAGES:
        page = doc[page_num - 1]
        features = analyze_page_features(page)
        route = route_page(features)

        if route == "VLM_PAGE_IMAGE":
            print(
                f"{page_num:>4}  {route:<15}  {'SKIPPED (VLM)':<18}  "
                f"{features['text_char_count']:>6}  {'-':>6}  {'-':>6}"
            )
            continue

        result = extract_page_content(page, page_num, route)
        print(
            f"{page_num:>4}  {route:<15}  {'EXTRACTED':<18}  "
            f"{result['chars']:>6}  {result['blocks']:>6}  {result['tables']:>6}"
        )

    print(f"\nSaved extracted verification files to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
