"""Preprocessing and chunking utilities.

This script will:
- Walk `extracted_dir` (default `src/data/extracted`) and for each PDF folder
  collect text sources (parser `texts/` and OCR `ocr/*.txt`).
- Convert simple table JSONs to textual form and include them as text sources.
- Normalize text and split into character-based chunks with overlap.
- Save per-PDF chunk files under `out_dir` (default `src/data/chunks`).

Usage:
    python src/chunking.py --extracted-dir src/data/extracted --out-dir src/data/chunks

Configurable options: `--chunk-size` and `--overlap` (in characters).
"""
from pathlib import Path
import os
import json
import re
from typing import List, Dict
from dotenv import load_dotenv
_ = load_dotenv()

# support running as script or import
try:
    from .config import EXTRACTED_DIR
except Exception:
    try:
        from src.config import EXTRACTED_DIR
    except Exception:
        EXTRACTED_DIR = os.environ.get('EXTRACTED_DIR', 'src/data/extracted')

try:
    from .utils.io import ensure_dir
except Exception:
    try:
        from src.utils.io import ensure_dir
    except Exception:
        def ensure_dir(p):
            Path(p).mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    """Simple normalization: unify whitespace and strip."""
    # replace multiple whitespace with single space, preserve paragraph breaks
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    # collapse repeated newlines to two (paragraph) then collapse spaces
    text = re.sub('\n{3,}', '\n\n', text)
    # remove trailing/leading whitespace on each line
    lines = [ln.strip() for ln in text.splitlines()]
    text = '\n'.join([ln for ln in lines if ln != ''])
    text = re.sub('\s+', ' ', text)
    return text.strip()


def table_json_to_text(table_json_path: Path) -> str:
    """Convert a table JSON (with headers+rows) into a readable text block."""
    try:
        with open(table_json_path, 'r', encoding='utf-8') as f:
            tbl = json.load(f)
    except Exception:
        return ''
    headers = tbl.get('headers') or []
    rows = tbl.get('rows') or []
    out = []
    if headers:
        out.append(' | '.join(headers))
        out.append('-' * min(200, max(10, len(' | '.join(headers)))))
    for r in rows:
        # ensure strings
        out.append(' | '.join([str(c) for c in r]))
    return '\n'.join(out)


def collect_sources_for_pdf(pdf_dir: Path) -> List[Dict]:
    """Collect textual sources (text files, OCR, and tables) for a PDF folder.

    Returns list of dicts: { 'path': str, 'page': int|None, 'text': str, 'source': 'ocr'|'text'|'table' }
    """
    sources = []
    texts_dir = pdf_dir / 'texts'
    ocr_dir = pdf_dir / 'ocr'
    tables_dir = pdf_dir / 'tables'

    def page_from_name(p: Path):
        m = re.search(r'page(\d+)', p.name)
        return int(m.group(1)) if m else None

    if texts_dir.exists():
        for f in sorted(texts_dir.glob('*.txt')):
            try:
                t = open(f, 'r', encoding='utf-8').read()
            except Exception:
                t = ''
            sources.append({'path': str(f), 'page': page_from_name(f), 'text': t, 'source': 'text'})

    if ocr_dir.exists():
        for f in sorted(ocr_dir.glob('*.txt')):
            try:
                t = open(f, 'r', encoding='utf-8').read()
            except Exception:
                t = ''
            sources.append({'path': str(f), 'page': page_from_name(f), 'text': t, 'source': 'ocr'})

    if tables_dir.exists():
        for f in sorted(tables_dir.glob('*.json')):
            t = table_json_to_text(f)
            if t:
                sources.append({'path': str(f), 'page': page_from_name(f), 'text': t, 'source': 'table'})

    return sources


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
    """Chunk a text string into overlapping chunks (character based).

    Returns list of dicts: { 'start': int, 'end': int, 'text': str }
    """
    if not text:
        return []
    length = len(text)
    if chunk_size <= 0:
        raise ValueError('chunk_size must be > 0')
    if overlap >= chunk_size:
        overlap = int(chunk_size * 0.1)
    step = chunk_size - overlap
    chunks = []
    start = 0
    idx = 0
    while start < length:
        end = start + chunk_size
        piece = text[start:end]
        chunks.append({'id': idx, 'start': start, 'end': min(end, length), 'text': piece})
        idx += 1
        start += step
    return chunks


def process_all(extracted_dir: str = EXTRACTED_DIR, out_dir: str = 'src/data/chunks', chunk_size: int = 1000, overlap: int = 200):
    extracted_dir = Path(extracted_dir)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    summary = {'pdfs': []}
    for pdf_dir in sorted(extracted_dir.iterdir()):
        if not pdf_dir.is_dir():
            continue
        pdf_name = pdf_dir.name
        print('Processing', pdf_name)
        sources = collect_sources_for_pdf(pdf_dir)
        all_chunks = []
        chunk_id = 0
        for s in sources:
            text = normalize_text(s.get('text', ''))
            if not text:
                continue
            chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
            for c in chunks:
                c_meta = {
                    'chunk_id': f"{pdf_name}__{chunk_id}",
                    'pdf': pdf_name,
                    'source_path': s.get('path'),
                    'source_type': s.get('source'),
                    'page': s.get('page'),
                    'start': c['start'],
                    'end': c['end'],
                    'text': c['text'],
                }
                all_chunks.append(c_meta)
                chunk_id += 1

        out_path = out_dir / f"{pdf_name}_chunks.json"
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        summary['pdfs'].append({'pdf': pdf_name, 'chunks_file': str(out_path), 'n_chunks': len(all_chunks)})
        print(f"Wrote {len(all_chunks)} chunks to {out_path}")

    summary_path = out_dir / 'summary.json'
    with open(summary_path, 'w', encoding='utf-8') as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)
    print('Chunking complete. Summary at', summary_path)
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Preprocess and chunk extracted textual sources')
    parser.add_argument('--extracted-dir', default=EXTRACTED_DIR)
    parser.add_argument('--out-dir', default='src/data/chunks')
    parser.add_argument('--chunk-size', type=int, default=1000)
    parser.add_argument('--overlap', type=int, default=200)
    args = parser.parse_args()
    process_all(args.extracted_dir, args.out_dir, chunk_size=args.chunk_size, overlap=args.overlap)
