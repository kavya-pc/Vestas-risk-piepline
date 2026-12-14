import os
import fitz  # PyMuPDF

print("Step 1: Script started successfully!")

pdf_path = "data/VestasAnnualReport2025.pdf"
if not os.path.exists(pdf_path):
    print(f"ERROR: Could not find PDF at '{pdf_path}'.")
    print("Files currently inside data/:", os.listdir("data") if os.path.exists("data") else "data/ folder missing")
    raise SystemExit(1)

doc = fitz.open(pdf_path)
print(f"Step 2: Loaded PDF successfully! Total pages: {len(doc)}")

# Inspect printed page 51 (index 50) and printed page 72 (index 71)
for idx in [50, 71]:
    page = doc[idx]
    tables = page.find_tables()
    drawings = page.get_drawings()
    print(f"\n=== PDF Index {idx} (1-indexed page {idx + 1}) ===")
    print(f"Detected tables: {len(tables.tables)} | Vector drawings/icons: {len(drawings)}")
    print("First 300 characters of raw text:")
    print(page.get_text("text")[:300])