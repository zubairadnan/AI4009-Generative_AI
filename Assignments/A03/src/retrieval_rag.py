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
from typing import List, Dict, Optional
import textwrap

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


# Few-shot examples for RAG prompting (short, focused)
FEW_SHOT_EXAMPLES = [
    {
        'question': 'What is the mission of the university?',
        'answer': 'The mission is to provide high-quality education and foster research and innovation. Cite: (1__Annual_Report_2023-24, page:3).',
        'evidence': ['(1__Annual_Report_2023-24, page:3)']
    },
    {
        'question': 'Summarize the financial highlights for 2023.',
        'answer': 'Revenue grew by X% driven by Y; see (2__financials, page:5).',
        'evidence': ['(2__financials, page:5)']
    }
]


def _build_rag_prompt(context: str, query: str, few_shot: Optional[List[Dict]] = None):
    """Build the system and user messages for a RAG-style ChatCompletion.

    - `context` should be a concise assembly of image captions and text snippets with explicit citations.
    - `few_shot` is an optional list of examples to include to teach the LLM the desired answer style.
    Returns (system_message, user_message).
    """
    system = (
        'You are a concise, factual assistant that answers questions using the provided evidence. '
        'Always cite evidence inline as (PDF_NAME, page:N). If the information is not explicitly stated, synthesize a concise answer from the evidence and cite the pages used. '
        'If the evidence contradicts itself, say so and list the sources. Do not invent facts.'
    )
    user_parts = []
    if few_shot:
        user_parts.append('Examples:')
        for ex in few_shot:
            user_parts.append(f"Q: {ex['question']}\nA: {ex['answer']}\nEvidence: {', '.join(ex.get('evidence',[]))}\n---")
    user_parts.append('Context:')
    user_parts.append(context)
    user_parts.append(f"Question: {query}\n\nAnswer (concise, cite evidence):")
    user_message = '\n\n'.join(user_parts)
    return system, user_message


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


def answer(query: str, k: int = 5, index_dir: str = INDEX_DIR, max_context_chars: int = 3000, model: Optional[str] = None, temperature: float = 0.0, max_tokens: int = 512, few_shot: Optional[List[Dict]] = None):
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

    # build prompt
    sys_msg, user_msg = _build_rag_prompt(context, query, few_shot=few_shot or FEW_SHOT_EXAMPLES)

    if openai is None:
        raise RuntimeError('openai not installed')
    openai.api_key = OPENAI_API_KEY
    model_to_use = model or CHAT_MODEL
    try:
        resp = openai.ChatCompletion.create(
            model=model_to_use,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        txt = resp['choices'][0]['message']['content']
    except Exception as e:
        raise RuntimeError('Chat completion failed: ' + str(e))
    return {'answer': txt, 'retrieved': hits}


def _get_image_caption_from_ocr(img_meta: Dict):
    """Try to find OCR/text for the image's page and return it as a short caption.

    Expects `img_meta` to contain keys `pdf`, `path`, and `page`.
    Looks for files under `src/data/extracted/<pdf>/ocr` or `src/data/extracted/<pdf>/texts`.
    """
    pdf = img_meta.get('pdf')
    page = img_meta.get('page')
    if not pdf or not page:
        return ''
    # try ocr location patterns
    base = Path('src') / 'data' / 'extracted' / pdf
    candidates = []
    ocr_dir = base / 'ocr'
    if ocr_dir.exists():
        # look for files containing page number
        for f in ocr_dir.glob('*'):
            if f.is_file() and str(page).zfill(3) in f.name:
                candidates.append(f)
    # also try texts directory
    texts_dir = base / 'texts'
    if texts_dir.exists():
        for f in texts_dir.glob('*'):
            if f.is_file() and str(page).zfill(3) in f.name:
                candidates.append(f)
    # pick first candidate and return a short excerpt
    for c in candidates:
        try:
            txt = c.read_text(encoding='utf-8')
            txt = txt.strip()
            if not txt:
                continue
            # pick first 300 chars, single-line
            one = ' '.join(txt.split())
            return one[:300]
        except Exception:
            continue
    return ''


def multimodal_answer(query: str, k_text: int = 3, k_image: int = 3, index_dir: str = INDEX_DIR, include_image_captions: bool = True, rerank_with_llm: bool = False, max_context_chars: int = 4000, model: Optional[str] = None, temperature: float = 0.0, max_tokens: int = 512, few_shot: Optional[List[Dict]] = None):
    """Late-fusion multimodal answer: retrieve text chunks and images, assemble context, and ask the LLM to answer.

    Returns dict: {'answer': str, 'text_hits': [...], 'image_hits': [...]}.
    """
    # retrieve
    text_hits = search(query, k=k_text, index_dir=index_dir)
    image_hits = image_search_text_to_image(query, k=k_image, index_dir=index_dir)

    # build evidence lists
    text_parts = []
    for h in text_hits:
        meta = h.get('meta', {})
        txt = h.get('text', '')
        src = f"({meta.get('pdf')}, page:{meta.get('page')})"
        text_parts.append({'src': src, 'text': txt, 'score': h.get('score', 0.0)})

    image_parts = []
    for im in image_hits:
        meta = im.get('meta', {})
        caption = ''
        if include_image_captions:
            # prefer caption stored in metadata (from BLIP or OCR preprocessing)
            caption = meta.get('caption') or _get_image_caption_from_ocr(meta)
        src = f"({meta.get('pdf')}, page:{meta.get('page')})"
        image_parts.append({'src': src, 'caption': caption, 'path': meta.get('path'), 'score': im.get('score', 0.0)})

    # Optionally rerank evidence using LLM (simple scoring prompt)
    if rerank_with_llm and openai is not None:
        openai.api_key = OPENAI_API_KEY
        # Build a compact prompt asking to rank items; keep small to control cost
        candidates = []
        for t in text_parts:
            candidates.append({'type': 'text', 'src': t['src'], 'content': t['text'][:400]})
        for i in image_parts:
            candidates.append({'type': 'image', 'src': i['src'], 'content': i['caption'][:400]})
        # ask LLM to return indices in preferred order as a JSON list
        ranking_prompt = (
            'Rank the following evidence items by relevance to the question. ' 
            f'Question: "{query}"\n\nItems:\n'
        )
        for idx, c in enumerate(candidates):
            ranking_prompt += f"{idx}. [{c['type']}] {c['src']} - {c['content']}\n"
        ranking_prompt += '\nReturn a JSON list of indices in best->worst order.'
        try:
            resp = openai.ChatCompletion.create(
                model=CHAT_MODEL,
                messages=[
                    {'role': 'system', 'content': 'You are an assistant that ranks relevance.'},
                    {'role': 'user', 'content': ranking_prompt},
                ],
                max_tokens=256,
                temperature=0.0,
            )
            out = resp['choices'][0]['message']['content']
            import re
            import ast
            # attempt to extract JSON/list
            m = re.search(r'\[.*\]', out, re.S)
            if m:
                ordering = ast.literal_eval(m.group(0))
            else:
                ordering = None
        except Exception:
            ordering = None
        if ordering:
            # reorder candidates according to ordering
            reordered = [candidates[i] for i in ordering if 0 <= i < len(candidates)]
            # split back to text_parts and image_parts preserving new order
            new_text = []
            new_images = []
            t_iter = iter(text_parts)
            i_iter = iter(image_parts)
            # simpler: rebuild by matching src strings
            src_to_text = {t['src']: t for t in text_parts}
            src_to_image = {i['src']: i for i in image_parts}
            for c in reordered:
                if c['type'] == 'text' and c['src'] in src_to_text:
                    new_text.append(src_to_text[c['src']])
                if c['type'] == 'image' and c['src'] in src_to_image:
                    new_images.append(src_to_image[c['src']])
            text_parts = new_text
            image_parts = new_images

    # assemble a combined context for the LLM
    parts = []
    parts.append('Image captions / OCR:')
    for i in image_parts:
        parts.append(f"Source: {i['src']}\nCaption: {i['caption'] or '(no caption)'}\nPath: {i.get('path')}")
    parts.append('\nText snippets:')
    # build text snippets safely (we'll re-open files for full snippets)
    # use the already-loaded text in text_hits
    for idx, t in enumerate(text_parts):
        parts.append(f"{t['src']}\n{t['text'][:1000]}")

    context = '\n\n---\n\n'.join(parts)
    if len(context) > max_context_chars:
        context = context[:max_context_chars]

    sys_msg, user_msg = _build_rag_prompt(context, query, few_shot=(few_shot or FEW_SHOT_EXAMPLES))

    if openai is None:
        raise RuntimeError('openai not installed')
    openai.api_key = OPENAI_API_KEY
    model_to_use = model or CHAT_MODEL
    try:
        resp = openai.ChatCompletion.create(
            model=model_to_use,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        answer_text = resp['choices'][0]['message']['content']
    except Exception as e:
        raise RuntimeError('Chat completion failed: ' + str(e))

    return {'answer': answer_text, 'text_hits': text_parts, 'image_hits': image_parts}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Search FAISS and optionally ask OpenAI Chat to answer using retrieved context')
    parser.add_argument('--query', required=False, default='')
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--answer', action='store_true', help='Also ask the LLM to generate an answer')
    parser.add_argument('--index-dir', default=INDEX_DIR)
    parser.add_argument('--image-text', action='store_true', help='Run text->image search (CLIP text encoder)')
    parser.add_argument('--image-query-image', type=str, default=None, help='Path to an image file to run image->image search')
    parser.add_argument('--chat-model', type=str, default=None, help='Override chat model for LLM calls')
    parser.add_argument('--temperature', type=float, default=0.0, help='Temperature for LLM calls')
    parser.add_argument('--max-tokens', type=int, default=512, help='Max tokens for LLM responses')
    args = parser.parse_args()
    # Validate combinations: make --query optional overall, but required for text-based searches
    if args.image_text and not args.query:
        parser.error('--image-text requires --query to be provided')
    if not args.query and not args.image_text and not args.image_query_image:
        parser.error('Either --query (for text searches / text->image) or --image-query-image (for image->image) must be provided')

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
        out = answer(args.query, k=args.k, index_dir=args.index_dir, model=args.chat_model, temperature=args.temperature, max_tokens=args.max_tokens)
        print('\n=== Answer ===\n')
        print(out['answer'])
        print('\n=== Retrieved ===\n')
        for r in out['retrieved']:
            print(f"score={r['score']:.4f} pdf={r['meta'].get('pdf')} page={r['meta'].get('page')}\n{r['text'][:500]}\n---\n")
    else:
        res = search(args.query, k=args.k, index_dir=args.index_dir)
        for r in res:
            print(f"score={r['score']:.4f} pdf={r['meta'].get('pdf')} page={r['meta'].get('page')}\n{r['text'][:500]}\n---\n")
