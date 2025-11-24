"""Create OpenAI text embeddings for chunks and persist into a FAISS index.

Usage:
    python src/embeddings_faiss.py --chunks-dir src/data/chunks --out-dir src/data/indexes

Requirements:
    - `openai` package installed and `OPENAI_API_KEY` set in env or .env
    - `faiss` or `faiss-cpu` installed

The script:
    - loads chunk files (`*_chunks.json`) from `chunks_dir`,
    - batches texts and requests embeddings from OpenAI,
    - normalizes vectors (L2) and builds a FAISS IndexFlatIP index (cosine via normalized inner product),
    - writes `faiss.index` and `metadata.json` mapping index positions to chunk metadata.
"""
from pathlib import Path
import os
import json
import time
from typing import List

try:
    import openai
except Exception:
    openai = None

try:
    import faiss
except Exception:
    faiss = None

from dotenv import load_dotenv
_ = load_dotenv()

# Config
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
EMBEDDING_MODEL = os.environ.get('EMBEDDING_MODEL', 'text-embedding-3-small')
BATCH_SIZE = int(os.environ.get('EMBED_BATCH_SIZE', '64'))


def load_chunks(chunks_dir: str) -> List[dict]:
    chunks = []
    p = Path(chunks_dir)
    for f in sorted(p.glob('*_chunks.json')):
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                data = json.load(fh)
            chunks.extend(data)
        except Exception as e:
            print('Warning: failed to load', f, e)
    return chunks


def get_openai_embeddings(texts: List[str], model: str = EMBEDDING_MODEL, batch_size: int = BATCH_SIZE):
    if openai is None:
        raise RuntimeError('openai package not installed')
    if not OPENAI_API_KEY:
        raise RuntimeError('OPENAI_API_KEY not set in environment')
    openai.api_key = OPENAI_API_KEY
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        try:
            resp = openai.Embedding.create(model=model, input=batch)
            for item in resp['data']:
                embeddings.append(item['embedding'])
        except Exception as e:
            print('Embedding request failed for batch starting at', i, e)
            # backoff and retry once
            time.sleep(2)
            try:
                resp = openai.Embedding.create(model=model, input=batch)
                for item in resp['data']:
                    embeddings.append(item['embedding'])
            except Exception as e2:
                print('Retry failed:', e2)
                # fill with zero vectors to keep alignment
                dim = 1536 if 'large' in model else 1536
                for _ in batch:
                    embeddings.append([0.0] * dim)
    return embeddings


def build_faiss_index(embeddings, dim: int):
    import numpy as np
    if faiss is None:
        raise RuntimeError('faiss not installed')
    arr = np.array(embeddings, dtype='float32')
    # normalize rows to unit length (for cosine similarity using inner product)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = arr / norms
    index = faiss.IndexFlatIP(dim)
    index.add(arr)
    return index


def persist_index(index, out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx_path = out / 'faiss.index'
    try:
        faiss.write_index(index, str(idx_path))
    except Exception as e:
        print('Failed to write FAISS index:', e)
    return str(idx_path)


def main(chunks_dir: str = 'src/data/chunks', out_dir: str = 'src/data/indexes', model: str = EMBEDDING_MODEL):
    chunks = load_chunks(chunks_dir)
    if not chunks:
        print('No chunks found in', chunks_dir)
        return
    texts = [c.get('text', '') for c in chunks]
    print(f'Loaded {len(texts)} chunks. Requesting embeddings with model {model}...')
    embs = get_openai_embeddings(texts, model=model)
    dim = len(embs[0])
    print('Embedding dimension:', dim)
    index = build_faiss_index(embs, dim)
    idx_path = persist_index(index, out_dir)
    # persist metadata mapping index -> chunk metadata (without full text to save space)
    meta = []
    for c in chunks:
        meta.append({
            'chunk_id': c.get('chunk_id'),
            'pdf': c.get('pdf'),
            'source_path': c.get('source_path'),
            'source_type': c.get('source_type'),
            'page': c.get('page'),
            'start': c.get('start'),
            'end': c.get('end')
        })
    meta_path = Path(out_dir) / 'metadata.json'
    with open(meta_path, 'w', encoding='utf-8') as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    print('Saved index to', idx_path)
    print('Saved metadata to', meta_path)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Build OpenAI embeddings and FAISS index from chunk files')
    parser.add_argument('--chunks-dir', default='src/data/chunks')
    parser.add_argument('--out-dir', default='src/data/indexes')
    parser.add_argument('--model', default=EMBEDDING_MODEL)
    args = parser.parse_args()
    main(args.chunks_dir, args.out_dir, args.model)
