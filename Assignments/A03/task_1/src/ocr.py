"""OCR utilities: run Tesseract on composite images and update metadata.

This script looks for composite images saved by the parser (files containing
"_composite.png"), runs `pytesseract` to extract text and line-level data,
saves plain text and a JSON with confidences under `ocr/`, and updates the
PDF `metadata.json` to include OCR entries for each image.
"""
from pathlib import Path
import json
import os
from PIL import Image
import pytesseract
from dotenv import load_dotenv
_ = load_dotenv()

# support running as `python src/ocr.py` or as package import
try:
    from .config import EXTRACTED_DIR, TESSERACT_CMD, TESSDATA_PREFIX
except Exception:
    try:
        from src.config import EXTRACTED_DIR, TESSERACT_CMD, TESSDATA_PREFIX
    except Exception:
        EXTRACTED_DIR = os.environ.get('EXTRACTED_DIR', 'src/data/extracted')
        TESSERACT_CMD = os.environ.get('TESSERACT_CMD')
        TESSDATA_PREFIX = os.environ.get('TESSDATA_PREFIX')

try:
    from .utils.io import save_json, ensure_dir, load_json
except Exception:
    try:
        from src.utils.io import save_json, ensure_dir, load_json
    except Exception:
        # minimal fallbacks
        def ensure_dir(p):
            Path(p).mkdir(parents=True, exist_ok=True)
        def save_json(p, obj):
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
        def load_json(p):
            with open(p, 'r', encoding='utf-8') as f:
                return json.load(f)

import shutil
import subprocess
import csv

# timeout (seconds) for tesseract calls
OCR_TIMEOUT = int(os.getenv("OCR_TIMEOUT", "30"))


def _resolve_tesseract_cmd():
    """Return a resolved tesseract command path (string).

    Tries `TESSERACT_CMD` from config, falling back to shutil.which('tesseract').
    If a directory is provided, appends 'tesseract.exe' on Windows.
    """
    if TESSERACT_CMD:
        p = Path(TESSERACT_CMD)
        if p.is_dir():
            exe = p / "tesseract.exe"
            if exe.exists():
                return str(exe)
            return str(p)
        return str(p)
    which = shutil.which('tesseract')
    return which


def _tess_env():
    env = os.environ.copy()
    if TESSDATA_PREFIX:
        env['TESSDATA_PREFIX'] = TESSDATA_PREFIX
    return env


def _run_tesseract_subprocess(image_path: Path, mode: str = 'text', lang: str = 'eng', timeout: int = OCR_TIMEOUT):
    """Run tesseract as a subprocess on `image_path`.

    mode: 'text' -> plain text stdout, 'tsv' -> TSV stdout similar to pytesseract.image_to_data
    Returns (stdout_text, stderr_text, returncode)
    """
    cmd = _resolve_tesseract_cmd()
    if not cmd:
        raise RuntimeError('Tesseract binary not found')

    args = [cmd, str(image_path), 'stdout', '-l', lang]
    if mode == 'tsv':
        args.append('tsv')

    try:
        # force UTF-8 decoding and replace any undecodable bytes to avoid
        # UnicodeDecodeError from platform default encodings (Windows cp1252)
        proc = subprocess.run(
            args,
            capture_output=True,
            encoding='utf-8',
            errors='replace',
            env=_tess_env(),
            timeout=timeout,
        )
        return proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        return '', f'TimeoutExpired: {e}', 124
    except Exception as e:
        return '', str(e), 1


def _parse_tsv_to_dict(tsv_text: str):
    """Parse tesseract TSV output into a dict matching pytesseract.Output.DICT shape.

    Returns a dict with keys mapping to lists (level,page_num,block_num,par_num,line_num,word_num,left,top,width,height,conf,text)
    """
    if not tsv_text:
        return {}
    reader = csv.reader(tsv_text.splitlines(), delimiter='\t')
    rows = list(reader)
    if not rows:
        return {}
    header = rows[0]
    cols = {h: [] for h in header}
    for r in rows[1:]:
        # pad row if shorter
        if len(r) < len(header):
            r += [''] * (len(header) - len(r))
        for h, v in zip(header, r):
            cols[h].append(v)
    return cols


def ocr_composites(extracted_dir: str = EXTRACTED_DIR):
    # resolve and show tesseract info
    cmd = _resolve_tesseract_cmd()
    print('Using tesseract command:', cmd)
    if TESSDATA_PREFIX:
        print('Using TESSDATA_PREFIX:', TESSDATA_PREFIX)
    extracted_dir = Path(extracted_dir)
    results = []
    for pdf_dir in sorted(extracted_dir.iterdir()):
        if not pdf_dir.is_dir():
            continue
        images_dir = pdf_dir / "images"
        ocr_dir = pdf_dir / "ocr"
        ensure_dir(ocr_dir)

        meta_path = pdf_dir / "metadata.json"
        metadata = []
        if meta_path.exists():
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
            except Exception:
                metadata = []

        # Map image path -> metadata index
        path_to_meta_idx = {m.get('path'): idx for idx, m in enumerate(metadata) if m.get('path')}

        for img in sorted(images_dir.glob("*_composite.*")):
            print(f"Processing image: {img}")
            try:
                im = Image.open(img)
            except Exception as e:
                print(f"Warning: cannot open image {img}: {e}")
                continue
            # OCR: full text via subprocess
            try:
                stdout, stderr, code = _run_tesseract_subprocess(img, mode='text')
                if code != 0:
                    print(f"Warning: tesseract text subprocess failed for {img}: {stderr}")
                    # fallback to pytesseract (less isolated)
                    try:
                        text = pytesseract.image_to_string(im, lang='eng')
                    except Exception as e:
                        print(f"Fallback pytesseract failed for text on {img}: {e}")
                        text = ""
                else:
                    text = stdout
            except Exception as e:
                print(f"Warning: tesseract text invocation failed for {img}: {e}")
                text = ""

            txt_path = ocr_dir / (img.stem + ".txt")
            with open(txt_path, 'w', encoding='utf-8') as tf:
                tf.write(text or "")

            # OCR: detailed TSV via subprocess -> parse into dict like pytesseract
            try:
                stdout, stderr, code = _run_tesseract_subprocess(img, mode='tsv')
                if code != 0:
                    print(f"Warning: tesseract tsv subprocess failed for {img}: {stderr}")
                    # fallback to pytesseract.image_to_data
                    try:
                        data = pytesseract.image_to_data(im, output_type=pytesseract.Output.DICT, lang='eng')
                    except Exception as e:
                        print(f"Fallback pytesseract failed for data on {img}: {e}")
                        data = {}
                else:
                    data = _parse_tsv_to_dict(stdout)
            except Exception as e:
                print(f"Warning: tesseract tsv invocation failed for {img}: {e}")
                data = {}

            # Compute simple confidence metric (mean of confidences where available)
            confidences = []
            if isinstance(data, dict) and 'conf' in data:
                for c in data['conf']:
                    try:
                        ci = float(c)
                        if ci >= 0:
                            confidences.append(ci)
                    except Exception:
                        continue
            mean_conf = sum(confidences) / len(confidences) if confidences else None

            json_path = ocr_dir / (img.stem + ".ocr.json")
            ocr_payload = {
                "image": str(img),
                "text_path": str(txt_path),
                "mean_confidence": mean_conf,
                "data": data,
            }
            with open(json_path, 'w', encoding='utf-8') as jf:
                json.dump(ocr_payload, jf, ensure_ascii=False, indent=2)

            # Update metadata.json if possible
            meta_idx = path_to_meta_idx.get(str(img))
            if meta_idx is not None:
                metadata[meta_idx]['ocr_text'] = str(txt_path)
                metadata[meta_idx]['ocr_json'] = str(json_path)
                metadata[meta_idx]['ocr_confidence'] = mean_conf
            else:
                # Append a new metadata entry for this OCR
                metadata.append({
                    "id": None,
                    "type": "ocr",
                    "page": None,
                    "path": str(txt_path),
                    "ocr_json": str(json_path),
                    "ocr_confidence": mean_conf,
                })

            results.append({"pdf": pdf_dir.name, "image": str(img), "text": str(txt_path), "conf": mean_conf})

        # Write back metadata (overwrite)
        try:
            with open(meta_path, 'w', encoding='utf-8') as mf:
                json.dump(metadata, mf, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Warning: failed to write metadata for {pdf_dir}: {e}")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run OCR over composite images in extracted data')
    parser.add_argument('--extracted-dir', default=EXTRACTED_DIR)
    args = parser.parse_args()
    res = ocr_composites(args.extracted_dir)
    print('OCR done. Processed', len(res), 'images')
