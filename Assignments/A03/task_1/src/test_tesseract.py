"""Simple diagnostic for Tesseract installation and tessdata availability.

Run this script to verify that the Tesseract executable and the tessdata
directory are accessible to the current Python process.

Usage:
    python src/test_tesseract.py

Exits with code 0 on success, non-zero on failure.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from dotenv import load_dotenv

_ = load_dotenv()

try:
    from .config import TESSERACT_CMD, TESSDATA_PREFIX
except Exception:
    # allow running as script from project root without package import
    try:
        from src.config import TESSERACT_CMD, TESSDATA_PREFIX
    except Exception:
        TESSERACT_CMD = os.environ.get("TESSERACT_CMD")
        TESSDATA_PREFIX = os.environ.get("TESSDATA_PREFIX")


def check_executable(path):
    p = Path(path)
    ok = p.exists() and p.is_file()
    exec_ok = os.access(str(p), os.X_OK)
    return ok, exec_ok


def find_tesseract():
    # Priority: explicit TESSERACT_CMD, then PATH via shutil.which
    if TESSERACT_CMD:
        yield ('env TESSERACT_CMD', TESSERACT_CMD)
    which = shutil.which('tesseract')
    if which:
        yield ('PATH (shutil.which)', which)


def run_version(cmd):
    try:
        proc = subprocess.run([cmd, '--version'], capture_output=True, text=True, timeout=10)
        return proc.returncode, proc.stdout.splitlines()[0] if proc.stdout else proc.stderr.splitlines()[0]
    except Exception as e:
        return 1, str(e)


def check_tessdata(prefix):
    if not prefix:
        prefix = os.environ.get('TESSDATA_PREFIX')
    if not prefix:
        return False, 'TESSDATA_PREFIX not set'
    p = Path(prefix)
    if not p.exists() or not p.is_dir():
        return False, f'{prefix} does not exist or is not a directory'
    # look for traineddata files
    files = list(p.glob('*.traineddata'))
    if not files:
        return False, f'No .traineddata files found in {prefix}'
    return True, f'Found {len(files)} traineddata files (example: {files[0].name})'


def main():
    print('Tesseract diagnostic')
    print('---------------------')
    print('TESSERACT_CMD (config/env):', TESSERACT_CMD)
    print('TESSDATA_PREFIX (config/env):', TESSDATA_PREFIX)

    found_any = False
    for src, cmd in find_tesseract():
        print(f'Checking {src} -> {cmd}')
        ok, exec_ok = check_executable(cmd)
        print('  exists:', ok, 'executable-bit:', exec_ok)
        code, out = run_version(cmd)
        print('  tesseract --version ->', code, out)
        if code == 0:
            found_any = True
            break

    if not found_any:
        print('\nERROR: No working tesseract binary found. Please set TESSERACT_CMD to the full path to tesseract.exe or ensure tesseract is on PATH.')
        sys.exit(2)

    ok, msg = check_tessdata(TESSDATA_PREFIX)
    print('Tessdata check ->', ok, msg)
    if not ok:
        print('\nERROR: tessdata not usable. Set TESSDATA_PREFIX to the tessdata folder that contains language files, e.g. .../tessdata')
        sys.exit(3)

    print('\nAll checks passed. Tesseract is callable and tessdata appears available.')
    sys.exit(0)


if __name__ == '__main__':
    main()
