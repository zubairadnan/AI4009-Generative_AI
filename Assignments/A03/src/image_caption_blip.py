"""Generate BLIP captions for page composite images and update metadata_images.json.

Usage:
  python src/image_caption_blip.py --index-dir src/data/indexes --device cpu

This script will:
- Load `metadata_images.json` under the index dir.
- For each image entry, attempt to fetch an OCR-derived caption by calling
  `retrieval_rag._get_image_caption_from_ocr` (if available).
- If no OCR caption is found, generate a caption with BLIP and set
  `caption` and `caption_source` fields on the entry.
- Save a backup of the original metadata file and write the updated file.
"""
from pathlib import Path
import argparse
import json
import sys

try:
    import torch
    from transformers import BlipProcessor, BlipForConditionalGeneration
    from PIL import Image
except Exception:
    torch = None


def load_meta(meta_path: Path):
    return json.loads(meta_path.read_text(encoding='utf-8'))


def save_meta(meta_path: Path, data):
    bak = meta_path.with_suffix('.json.bak')
    meta_path.replace(bak) if meta_path.exists() else None
    meta_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def generate_blip_caption(image_path: str, processor, model, device='cpu'):
    try:
        img = Image.open(image_path).convert('RGB')
    except Exception:
        return ''
    inputs = processor(images=img, return_tensors='pt').to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=50)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption


def main(index_dir: str = 'src/data/indexes', device: str = 'cpu'):
    idx = Path(index_dir)
    meta_path = idx / 'metadata_images.json'
    if not meta_path.exists():
        print('metadata_images.json not found in', index_dir)
        sys.exit(1)

    data = load_meta(meta_path)

    # attempt to import OCR helper from retrieval_rag
    ocr_helper = None
    try:
        from retrieval_rag import _get_image_caption_from_ocr
        ocr_helper = _get_image_caption_from_ocr
    except Exception:
        ocr_helper = None

    # prepare BLIP model if available
    blip_processor = None
    blip_model = None
    if torch is not None:
        try:
            blip_processor = BlipProcessor.from_pretrained('Salesforce/blip-image-captioning-base')
            blip_model = BlipForConditionalGeneration.from_pretrained('Salesforce/blip-image-captioning-base')
            blip_model = blip_model.to(device)
        except Exception as e:
            print('Warning: failed to load BLIP model:', e)
            blip_processor = None
            blip_model = None

    updated = False
    for entry in data:
        # skip if caption already present
        if entry.get('caption'):
            continue
        caption = ''
        source = ''
        # try OCR first if helper available
        if ocr_helper is not None:
            try:
                caption = ocr_helper(entry)
            except Exception:
                caption = ''
        if caption:
            source = 'ocr'
        else:
            # fallback to BLIP if model loaded
            if blip_processor and blip_model and torch is not None:
                try:
                    c = generate_blip_caption(entry.get('path'), blip_processor, blip_model, device=device)
                    if c:
                        caption = c
                        source = 'blip'
                except Exception as e:
                    print('BLIP caption failed for', entry.get('path'), e)

        entry['caption'] = caption or ''
        entry['caption_source'] = source or ''
        updated = True

    if updated:
        # backup original and write new file
        bak = Path(index_dir) / 'metadata_images.json.bak'
        if not bak.exists():
            (Path(index_dir) / 'metadata_images.json').replace(bak)
        (Path(index_dir) / 'metadata_images.json').write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Updated metadata_images.json with captions (backup saved).')
    else:
        print('No updates necessary; captions already present.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index-dir', default='src/data/indexes')
    parser.add_argument('--device', default='cuda' if torch and torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    main(index_dir=args.index_dir, device=args.device)
