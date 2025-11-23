"""Retrieval and RAG utilities: search FAISS and run OpenAI Chat with retrieved context.

Provides:
- `search(query, k)` -> returns top-k chunks with scores and text snippets
- `answer(query, k)` -> assembles retrieved context and asks OpenAI Chat to generate an answer

Usage examples:
  python src/retrieval_rag.py --query "What is the university vision?" --k 5
"""
from pathlib import Path
import os
import json
from typing import List, Dict

from dotenv import load_dotenv
_ = load_dotenv()

try:
    import openai
except Exception:
    openai = None

try:
    import faiss
except Exception:
    faiss = None

import numpy as np
try:
    import torch
    from transformers import CLIPProcessor, CLIPModel
except Exception:
    torch = None
    CLIPProcessor = None
    CLIPModel = None

# Config: use env or defaults
EMB_MODEL = os.environ.get('EMBEDDING_MODEL', 'text-embedding-3-small')
CHAT_MODEL = os.environ.get('CHAT_MODEL', os.environ.get('OPENAI_CHAT_MODEL', 'gpt-4o-mini'))
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')

INDEX_DIR = os.environ.get('INDEX_DIR', 'src/data/indexes')


def _load_index(index_dir: str = INDEX_DIR):
    idx_path = Path(index_dir) / 'faiss.index'
    meta_path = Path(index_dir) / 'metadata.json'
    if not idx_path.exists() or not meta_path.exists():
        raise FileNotFoundError('FAISS index or metadata not found in ' + index_dir)
    if faiss is None:
        raise RuntimeError('faiss not installed')
    index = faiss.read_index(str(idx_path))
    meta = json.loads(open(meta_path, 'r', encoding='utf-8').read())
    return index, meta


def _load_image_index(index_dir: str = INDEX_DIR):
    idx_path = Path(index_dir) / 'faiss_images.index'
    meta_path = Path(index_dir) / 'metadata_images.json'
    if not idx_path.exists() or not meta_path.exists():
        raise FileNotFoundError('Image FAISS index or metadata not found in ' + index_dir)
    if faiss is None:
        raise RuntimeError('faiss not installed')
    index = faiss.read_index(str(idx_path))
    meta = json.loads(open(meta_path, 'r', encoding='utf-8').read())
    return index, meta


def _embed_query(query: str, model: str = EMB_MODEL):
    if openai is None:
        raise RuntimeError('openai not installed')
    if not OPENAI_API_KEY:
        raise RuntimeError('OPENAI_API_KEY not set')
    openai.api_key = OPENAI_API_KEY
    resp = openai.Embedding.create(model=model, input=[query])
    emb = resp['data'][0]['embedding']
    arr = np.array([emb], dtype='float32')
    # normalize for cosine via inner product
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    arr = arr / norm
    return arr


def _embed_text_with_clip(texts: List[str], model_name: str = 'openai/clip-vit-base-patch32', device: str = None):
    """Return normalized CLIP text embeddings for a list of texts as numpy array (N, D)."""
    if CLIPModel is None or CLIPProcessor is None:
        raise RuntimeError('transformers or CLIP not available. Install `transformers` and `torch`.')
    if device is None:
        device = 'cuda' if torch and torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    all_emb = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = processor(text=batch, return_tensors='pt', padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            t_emb = model.get_text_features(**inputs)
        t_emb = t_emb.cpu().numpy()
        all_emb.append(t_emb)
    arr = np.vstack(all_emb).astype('float32')
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    return arr


def _embed_image_with_clip(image_paths: List[str], model_name: str = 'openai/clip-vit-base-patch32', device: str = None):
    """Return normalized CLIP image embeddings for a list of image paths as numpy array (N, D)."""
    if CLIPModel is None or CLIPProcessor is None:
        raise RuntimeError('transformers or CLIP not available. Install `transformers` and `torch`.')
    if device is None:
        device = 'cuda' if torch and torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    from PIL import Image
    all_emb = []
    batch_size = 16
    for i in range(0, len(image_paths), batch_size):
        batch = image_paths[i:i+batch_size]
        images = []
        for p in batch:
            try:
                img = Image.open(p).convert('RGB')
            except Exception:
                img = Image.new('RGB', (224, 224), color=(255, 255, 255))
            images.append(img)
        inputs = processor(images=images, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            i_emb = model.get_image_features(**inputs)
        i_emb = i_emb.cpu().numpy()
        all_emb.append(i_emb)
    arr = np.vstack(all_emb).astype('float32')
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    return arr


def _load_chunk_text(entry: Dict):
    # metadata holds 'source_path' and start/end char offsets
    sp = entry.get('source_path')
    start = entry.get('start')
    end = entry.get('end')
    if not sp:
        return ''
    try:
        with open(sp, 'r', encoding='utf-8') as f:
            full = f.read()
        if isinstance(start, int) and isinstance(end, int):
            return full[start:end]
        return full
    except Exception:
        return ''


def search(query: str, k: int = 5, index_dir: str = INDEX_DIR):
    index, meta = _load_index(index_dir)
    qv = _embed_query(query)
    D, I = index.search(qv, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(meta):
            continue
        entry = meta[idx]
        snippet = _load_chunk_text(entry)
        results.append({'score': float(score), 'index': int(idx), 'meta': entry, 'text': snippet})
    return results


def image_search_text_to_image(query: str, k: int = 5, index_dir: str = INDEX_DIR, clip_model: str = 'openai/clip-vit-base-patch32'):
    """Use CLIP text encoder to find images relevant to the text query."""
    img_index, img_meta = _load_image_index(index_dir)
    qv = _embed_text_with_clip([query], model_name=clip_model)
    D, I = img_index.search(qv, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(img_meta):
            continue
        entry = img_meta[idx]
        results.append({'score': float(score), 'index': int(idx), 'meta': entry})
    return results


def image_search_image_to_image(image_path: str, k: int = 5, index_dir: str = INDEX_DIR, clip_model: str = 'openai/clip-vit-base-patch32'):
    """Embed an input image with CLIP image encoder and search for visually similar images."""
    img_index, img_meta = _load_image_index(index_dir)
    qv = _embed_image_with_clip([image_path], model_name=clip_model)
    D, I = img_index.search(qv, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(img_meta):
            continue
        entry = img_meta[idx]
        results.append({'score': float(score), 'index': int(idx), 'meta': entry})
    return results


def answer(query: str, k: int = 5, index_dir: str = INDEX_DIR, max_context_chars: int = 3000):
    # get top-k
    hits = search(query, k=k, index_dir=index_dir)
    # assemble context
    parts = []
    for h in hits:
        txt = h.get('text', '')
        meta = h.get('meta', {})
        header = f"Source: {meta.get('pdf')} page:{meta.get('page')}"
        parts.append(header + '\n' + txt)
    context = '\n\n---\n\n'.join(parts)
    # truncate context to max_context_chars
    if len(context) > max_context_chars:
        context = context[:max_context_chars]

    system = (
        'You are a helpful assistant. Use the provided context to answer the user query. ' 
        'If the answer is not in the context, be honest and say you cannot find it.'
    )
    prompt = f"Context:\n{context}\n\nUser question: {query}\n\nAnswer:" 

    if openai is None:
        raise RuntimeError('openai not installed')
    openai.api_key = OPENAI_API_KEY
    # Use ChatCompletion for generation
    try:
        resp = openai.ChatCompletion.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            max_tokens=512,
            temperature=0.0,
        )
        txt = resp['choices'][0]['message']['content']
    except Exception as e:
        raise RuntimeError('Chat completion failed: ' + str(e))
    return {'answer': txt, 'retrieved': hits}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Search FAISS and optionally ask OpenAI Chat to answer using retrieved context')
    parser.add_argument('--query', required=True)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--answer', action='store_true', help='Also ask the LLM to generate an answer')
    parser.add_argument('--index-dir', default=INDEX_DIR)
    parser.add_argument('--image-text', action='store_true', help='Run text->image search (CLIP text encoder)')
    parser.add_argument('--image-query-image', type=str, default=None, help='Path to an image file to run image->image search')
    args = parser.parse_args()
    if args.image_text:
        imgs = image_search_text_to_image(args.query, k=args.k, index_dir=args.index_dir)
        print(f"Top {len(imgs)} images for query: {args.query}\n")
        for it in imgs:
            m = it['meta']
            print(f"score={it['score']:.4f} pdf={m.get('pdf')} page={m.get('page')} path={m.get('path')}")
        raise SystemExit(0)

    if args.image_query_image:
        imgs = image_search_image_to_image(args.image_query_image, k=args.k, index_dir=args.index_dir)
        print(f"Top {len(imgs)} visually similar images for: {args.image_query_image}\n")
        for it in imgs:
            m = it['meta']
            print(f"score={it['score']:.4f} pdf={m.get('pdf')} page={m.get('page')} path={m.get('path')}")
        raise SystemExit(0)

    if args.answer:
        out = answer(args.query, k=args.k, index_dir=args.index_dir)
        print('\n=== Answer ===\n')
        print(out['answer'])
        print('\n=== Retrieved ===\n')
        for r in out['retrieved']:
            print(f"score={r['score']:.4f} pdf={r['meta'].get('pdf')} page={r['meta'].get('page')}\n{r['text'][:500]}\n---\n")
    else:
        res = search(args.query, k=args.k, index_dir=args.index_dir)
        for r in res:
            print(f"score={r['score']:.4f} pdf={r['meta'].get('pdf')} page={r['meta'].get('page')}\n{r['text'][:500]}\n---\n")
