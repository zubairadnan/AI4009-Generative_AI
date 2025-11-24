"""Table extraction utilities using pdfplumber with lattice and stream strategies.

This module detects tables using two strategies (lattice and stream), filters
false positives, infers headers when possible, and writes structured JSON
objects with `headers` and `rows`.
"""
from pathlib import Path
import pdfplumber
import json
import uuid
import re
from typing import List


def _is_numeric(cell: str) -> bool:
    if cell is None:
        return False
    s = str(cell).strip()
    if s == "":
        return False
    # remove common formatting
    s2 = s.replace(',', '').replace('%', '').replace('(', '-').replace(')', '')
    # allow currency symbols
    s2 = re.sub(r"[^0-9+\-\.eE]", "", s2)
    try:
        float(s2)
        return True
    except Exception:
        return False


def _clean_table(raw_table: List[List]):
    cleaned = []
    for row in raw_table:
        if row is None:
            continue
        cleaned.append([cell if cell is not None else "" for cell in row])
    return cleaned


def _infer_headers(cleaned: List[List[str]]):
    if not cleaned:
        return [], []
    # If only one row, auto headers
    if len(cleaned) == 1:
        cols = len(cleaned[0])
        headers = [f"col_{i+1}" for i in range(cols)]
        return headers, cleaned

    # Consider first up to 3 rows as possible header candidates
    max_header_rows = min(3, len(cleaned))

    def row_header_score(row):
        # score combines: fraction non-numeric, fraction of short cells, fraction titlecased
        cells = [str(c).strip() for c in row]
        if not cells:
            return 0.0
        non_numeric = sum(1 for c in cells if not _is_numeric(c)) / len(cells)
        short_cells = sum(1 for c in cells if len(c) <= 40) / len(cells)
        titlecase = sum(1 for c in cells if any(w.istitle() for w in c.split())) / len(cells)
        # penalize rows that are mostly empty
        empty_frac = sum(1 for c in cells if c == "") / len(cells)
        score = 0.5 * non_numeric + 0.3 * short_cells + 0.2 * titlecase - 0.5 * empty_frac
        return score

    candidate_scores = []
    for r_idx in range(max_header_rows):
        candidate_scores.append((r_idx, row_header_score(cleaned[r_idx])))

    # pick best candidate row
    candidate_scores.sort(key=lambda x: x[1], reverse=True)
    best_idx, best_score = candidate_scores[0]

    # compute numeric ratio in the rows below the candidate to validate header
    below = cleaned[best_idx+1:best_idx+4]  # look a few rows below
    cols = max(len(r) for r in cleaned)
    numeric_below = 0
    tot_below = 0
    for r in below:
        for c in r:
            tot_below += 1
            if _is_numeric(c):
                numeric_below += 1
    numeric_ratio_below = (numeric_below / tot_below) if tot_below else 0

    # If best candidate has good score and below rows show numeric pattern, treat as header
    if best_score > 0.25 and numeric_ratio_below > 0.2:
        header_row = cleaned[best_idx]
        headers = [h if isinstance(h, str) and h.strip() != "" else f"col_{i+1}" for i, h in enumerate(header_row)]
        # rows start after the header row
        rows = cleaned[best_idx+1:]
        return headers, rows

    # Fallback: if first row non-numeric majority and rest have numeric pattern
    first = cleaned[0]
    rest = cleaned[1:]
    cols = max(len(r) for r in cleaned)
    numeric_ratio = []
    for c in range(cols):
        nums = 0
        tot = 0
        for r in rest:
            if c < len(r):
                tot += 1
                if _is_numeric(r[c]):
                    nums += 1
        numeric_ratio.append(nums / tot if tot > 0 else 0)
    first_non_numeric = sum(1 for cell in first if not _is_numeric(cell))
    rest_numeric_total = sum(numeric_ratio)
    if first_non_numeric >= max(1, len(first) // 2) and rest_numeric_total > 0:
        headers = [h if h.strip() != "" else f"col_{i+1}" for i, h in enumerate(first)]
        return headers, cleaned[1:]

    # Else auto headers
    headers = [f"col_{i+1}" for i in range(cols)]
    return headers, cleaned


def _table_confidence(cleaned: List[List[str]]):
    if not cleaned:
        return 0.0
    rows = len(cleaned)
    cols = max(len(r) for r in cleaned)
    total_cells = sum(len(r) for r in cleaned)
    empty_cells = sum(1 for r in cleaned for c in r if (not isinstance(c, str)) or c.strip() == "")
    empty_ratio = empty_cells / total_cells if total_cells else 1.0
    # confidence heuristic: more rows/cols and fewer empty cells -> higher
    conf = min(1.0, (rows * cols) / (rows * cols + 5) * (1 - empty_ratio))
    return round(conf, 3)


def extract_tables_from_pdf(pdf_path: str, out_dir: str):
    """Extract tables from a PDF and write structured JSON files.

    Returns a list of metadata entries for each saved table.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []

    with pdfplumber.open(pdf_path) as doc:
        for i, page in enumerate(doc.pages, start=1):
            page_candidates = []

            # Lattice strategy (lines)
            lattice_settings = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
            try:
                lattice_tables = page.extract_tables(table_settings=lattice_settings)
            except Exception:
                lattice_tables = []

            for t in lattice_tables:
                cleaned = _clean_table(t)
                page_candidates.append(("lattice", cleaned))

            # Stream strategy (text-based)
            stream_settings = {"vertical_strategy": "text", "horizontal_strategy": "text", "snap_tolerance": 3}
            try:
                stream_tables = page.extract_tables(table_settings=stream_settings)
            except Exception:
                stream_tables = []

            for t in stream_tables:
                cleaned = _clean_table(t)
                page_candidates.append(("stream", cleaned))

            # Deduplicate by content (simple string match)
            seen = set()
            for method, cleaned in page_candidates:
                key = json.dumps(cleaned, ensure_ascii=False)
                if key in seen:
                    continue
                seen.add(key)

                # Basic filtering
                rows = len(cleaned)
                cols = max((len(r) for r in cleaned), default=0)
                avg_len = 0
                total_cells = 0
                for r in cleaned:
                    for c in r:
                        total_cells += 1
                        avg_len += len(str(c))
                avg_len = (avg_len / total_cells) if total_cells else 0
                empty_cells = sum(1 for r in cleaned for c in r if (not isinstance(c, str)) or c.strip() == "")
                empty_ratio = empty_cells / total_cells if total_cells else 1.0

                # Heuristic rejection rules
                if rows < 2:
                    # single-row detections are often false positives (paragraphs)
                    if avg_len > 120:
                        # long single row -> likely paragraph
                        continue
                if cols < 1:
                    continue
                if empty_ratio > 0.8:
                    continue

                headers, rows_data = _infer_headers(cleaned)
                confidence = _table_confidence(cleaned)

                # Save as structured JSON
                fid = f"page_{i:03d}_table_{len(entries)+1}.json"
                table_path = out_dir / fid
                payload = {
                    "id": str(uuid.uuid4()),
                    "page": i,
                    "method": method,
                    "headers": headers,
                    "rows": rows_data,
                    "confidence": confidence,
                }
                with open(table_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)

                entries.append({
                    "id": payload["id"],
                    "type": "table",
                    "source_pdf": Path(pdf_path).stem,
                    "page": i,
                    "path": str(table_path),
                    "method": method,
                    "confidence": confidence,
                })

    return entries
