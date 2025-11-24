"""Compute image embeddings with CLIP and persist them into a FAISS index.

This script finds images under `extracted_dir/*/images`, computes CLIP image
embeddings (Hugging Face `transformers` CLIPModel), normalizes them, builds a
FAISS IndexFlatIP index (cosine via normalized inner product), and saves the
index and `metadata_images.json` in `out_dir`.

Usage:
    python src/image_embeddings.py --extracted-dir src/data/extracted --out-dir src/data/indexes

Requirements:
    pip install torch transformers pillow faiss-cpu numpy python-dotenv

Notes:
    - If you prefer OpenAI image embeddings, we can swap the embedding step.
    - The script will try to use GPU if `torch.cuda.is_available()`.
"""
from pathlib import Path
import os
import json
from typing import List, Dict

from dotenv import load_dotenv
_ = load_dotenv()

try:
    import torch
    from transformers import CLIPProcessor, CLIPModel
except Exception:
    torch = None
    CLIPProcessor = None
    CLIPModel = None

try:
    import faiss
except Exception:
    faiss = None

import numpy as np


def collect_images(extracted_dir: str) -> List[Dict]:
    extracted = Path(extracted_dir)
    imgs = []
    for pdf_dir in sorted(extracted.iterdir()):
        if not pdf_dir.is_dir():
            continue
        images_dir = pdf_dir / 'images'
        if not images_dir.exists():
            continue
        for im in sorted(images_dir.glob('*')):
            if im.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif']:
                continue
            # try to infer page number
            page = None
            try:
                import re
                m = re.search(r'page(\d+)', im.name)
                if m:
                    page = int(m.group(1))
            except Exception:
                page = None
            imgs.append({'pdf': pdf_dir.name, 'path': str(im), 'page': page})
    return imgs


def compute_clip_embeddings(image_paths: List[str], model_name: str = 'openai/clip-vit-base-patch32', batch_size: int = 32, use_gpu: bool = True):
    if CLIPModel is None or CLIPProcessor is None:
        raise RuntimeError('transformers or CLIP not available. Install `transformers` and `torch`.')
    device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    embeddings = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = []
        for p in batch_paths:
            try:
                from PIL import Image
                img = Image.open(p).convert('RGB')
                images.append(img)
            except Exception as e:
                print('Warning: failed to open', p, e)
                images.append(Image.new('RGB', (224, 224), color=(255, 255, 255)))
        inputs = processor(images=images, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            img_emb = model.get_image_features(**inputs)
        # move to cpu numpy
        img_emb = img_emb.cpu().numpy()
        embeddings.extend(img_emb.tolist())
    return embeddings


def build_and_persist_image_index(embeddings: List[List[float]], metadatas: List[Dict], out_dir: str):
    if faiss is None:
        raise RuntimeError('faiss not installed')
    arr = np.array(embeddings, dtype='float32')
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    dim = arr.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(arr)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx_path = out / 'faiss_images.index'
    faiss.write_index(index, str(idx_path))
    meta_path = out / 'metadata_images.json'
    with open(meta_path, 'w', encoding='utf-8') as mf:
        json.dump(metadatas, mf, ensure_ascii=False, indent=2)
    return str(idx_path), str(meta_path)


def main(extracted_dir: str = 'src/data/extracted', out_dir: str = 'src/data/indexes', model_name: str = 'openai/clip-vit-base-patch32', batch_size: int = 32, use_gpu: bool = True):
    imgs = collect_images(extracted_dir)
    if not imgs:
        print('No images found under', extracted_dir)
        return
    paths = [i['path'] for i in imgs]
    print(f'Found {len(paths)} images. Computing embeddings with {model_name} on', 'GPU' if use_gpu and torch and torch.cuda.is_available() else 'CPU')
    embs = compute_clip_embeddings(paths, model_name=model_name, batch_size=batch_size, use_gpu=use_gpu)
    print('Computed embeddings for', len(embs), 'images. Building FAISS index...')
    idx_path, meta_path = build_and_persist_image_index(embs, imgs, out_dir)
    print('Saved image index to', idx_path)
    print('Saved image metadata to', meta_path)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Compute CLIP image embeddings and build a FAISS index')
    parser.add_argument('--extracted-dir', default='src/data/extracted')
    parser.add_argument('--out-dir', default='src/data/indexes')
    parser.add_argument('--model', default='openai/clip-vit-base-patch32')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--no-gpu', dest='use_gpu', action='store_false')
    args = parser.parse_args()
    main(args.extracted_dir, args.out_dir, model_name=args.model, batch_size=args.batch_size, use_gpu=args.use_gpu)
