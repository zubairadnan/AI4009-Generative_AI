"""PDF parsing utilities: extract page text, tables, and images with metadata."""
from pathlib import Path
import os
import fitz  # PyMuPDF
import pdfplumber
import uuid
import json

from .config import DATA_DIR, EXTRACTED_DIR, KEEP_EMBEDDED_IMAGES
from .utils.io import ensure_dir, save_json
from .table_extractor import extract_tables_from_pdf


def _safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def extract_from_pdf(pdf_path: Path, out_base: Path):
    pdf_name = _safe_name(pdf_path.stem)
    out_pdf_dir = out_base / pdf_name
    images_dir = out_pdf_dir / "images"
    texts_dir = out_pdf_dir / "texts"
    tables_dir = out_pdf_dir / "tables"
    ensure_dir(images_dir)
    ensure_dir(texts_dir)
    ensure_dir(tables_dir)

    metadata = []

    # Use PyMuPDF for text and images
    doc = fitz.open(str(pdf_path))
    for page_number in range(len(doc)):
        page = doc[page_number]
        page_num = page_number + 1

        # Extract raw text
        text = page.get_text("text")
        text_path = texts_dir / f"page_{page_num:03d}.txt"
        ensure_dir(text_path.parent)
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(text)

        metadata.append({
            "id": str(uuid.uuid4()),
            "type": "text",
            "source_pdf": pdf_name,
            "page": page_num,
            "path": str(text_path),
            "snippet": text[:400].strip()
        })

        # Extract embedded images using page.get_images (more reliable)
        images = page.get_images(full=True)
        saved_images = 0
        if images:
            for img_index, img in enumerate(images, start=1):
                xref = img[0]
                try:
                    img_dict = doc.extract_image(xref)
                    img_bytes = img_dict.get("image")
                    img_ext = img_dict.get("ext", "png")
                except Exception as e:
                    print(f"Warning: failed to extract image xref={xref} on {pdf_name} page {page_num}: {e}")
                    img_bytes = None
                    img_ext = "png"

                img_name = f"{pdf_name}_page{page_num:03d}_img{img_index}.{img_ext}"
                img_path = images_dir / img_name
                embedded_saved = False
                if img_bytes and KEEP_EMBEDDED_IMAGES:
                    with open(img_path, "wb") as imf:
                        imf.write(img_bytes)
                    saved_images += 1
                    embedded_saved = True

                meta_entry = {
                    "id": str(uuid.uuid4()),
                    "type": "image",
                    "source_pdf": pdf_name,
                    "page": page_num,
                    "xref": xref,
                    "embedded_saved": embedded_saved,
                }
                # only set path when we've actually written the embedded image
                meta_entry["path"] = str(img_path) if embedded_saved else None
                metadata.append(meta_entry)
        # Always save a rasterized full-page composite image (ensures text-over-image is captured)
        try:
            composite_pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            composite_name = f"{pdf_name}_page{page_num:03d}_composite.png"
            composite_path = images_dir / composite_name
            composite_pix.save(str(composite_path))
            metadata.append({
                "id": str(uuid.uuid4()),
                "type": "image",
                "source_pdf": pdf_name,
                "page": page_num,
                "path": str(composite_path),
                "rasterized_fullpage": True,
            })
        except Exception as e:
            print(f"Warning: failed to rasterize composite page {page_num} of {pdf_name}: {e}")

        if saved_images == 0:
            print(f"No embedded images extracted for {pdf_name} page {page_num}; composite saved instead.")

    # Extract tables using the improved table extractor (lattice + stream + heuristics)
    try:
        table_entries = extract_tables_from_pdf(str(pdf_path), str(tables_dir))
        # table_entries already contain metadata dicts with `path`, `page`, `id`, etc.
        for te in table_entries:
            metadata.append(te)
    except Exception as e:
        print(f"Warning: table extraction failed for {pdf_name}: {e}")

    # Save metadata for this PDF
    meta_path = out_pdf_dir / "metadata.json"
    save_json(str(meta_path), metadata)

    return {
        "pdf": str(pdf_path),
        "pdf_name": pdf_name,
        "out_dir": str(out_pdf_dir),
        "num_items": len(metadata),
    }


def extract_all(data_dir: str = DATA_DIR, out_dir: str = EXTRACTED_DIR):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)

    results = []
    for pdf in sorted(data_dir.glob("*.pdf")):
        print(f"Processing {pdf.name}...")
        res = extract_from_pdf(pdf, out_dir)
        results.append(res)

    summary_path = out_dir / "summary.json"
    save_json(str(summary_path), results)
    print("Done. Summary saved to", summary_path)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract text, images, and tables from PDFs")
    parser.add_argument("--data-dir", default=DATA_DIR, help="Folder containing PDFs")
    parser.add_argument("--out-dir", default=EXTRACTED_DIR, help="Output folder for extracted assets")
    args = parser.parse_args()
    extract_all(args.data_dir, args.out_dir)
