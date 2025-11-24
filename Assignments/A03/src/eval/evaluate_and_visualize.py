"""Evaluation and visualization harness for image retrieval.

This script compares two text->image retrieval strategies:
- CLIP text->image via image embeddings (existing FAISS image index)
- Caption-based retrieval using CLIP text embeddings computed over captions

It computes Precision@K and nDCG@K over a small set of sample queries (user-provided JSON),
and produces a 2D embedding visualization (UMAP or t-SNE) of image embeddings annotated with captions.

Usage:
  python src/eval/evaluate_and_visualize.py --index-dir src/data/indexes --queries src/eval/sample_queries.json --k 5 --out outputs/eval_report.json

If no queries JSON is provided, the script prints instructions and exits.
"""
from pathlib import Path
import sys

# Ensure `src` is importable when running this script from the project root
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))
import json
import argparse
import math

from retrieval_rag import (
    search,
    _embed_text_with_clip,
    _load_index,
    _embed_query,
    answer,
)

# Add timing, numeric, and visualization libraries for text embedding viz and metrics
import time
import numpy as np
try:
    import umap
    _HAS_UMAP = True
except Exception:
    from sklearn.manifold import TSNE
    _HAS_UMAP = False
import matplotlib.pyplot as plt


def precision_at_k(retrieved, gold_set, k):
    if k == 0:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = 0
    for r in retrieved_k:
        meta = r.get('meta', {})
        key = (meta.get('pdf'), int(meta.get('page')) if meta.get('page') else None)
        if key in gold_set:
            hits += 1
    return hits / k


def dcg_at_k(retrieved, gold_set, k):
    dcg = 0.0
    for i, r in enumerate(retrieved[:k]):
        meta = r.get('meta', {})
        key = (meta.get('pdf'), int(meta.get('page')) if meta.get('page') else None)
        rel = 1.0 if key in gold_set else 0.0
        denom = math.log2(i + 2)
        dcg += rel / denom
    return dcg


def idcg_at_k(gold_set, k):
    # ideal DCG when all top-k are relevant: sum_{i=0..k-1} 1/log2(i+2)
    return sum([1.0 / math.log2(i + 2) for i in range(min(len(gold_set), k))])


def ndcg_at_k(retrieved, gold_set, k):
    idcg = idcg_at_k(gold_set, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(retrieved, gold_set, k) / idcg



def load_text_metadata(index_dir: str):
    meta_path = Path(index_dir) / 'metadata.json'
    if not meta_path.exists():
        raise FileNotFoundError('metadata.json not found in ' + index_dir)
    return json.loads(meta_path.read_text(encoding='utf-8'))


def _simple_bleu(reference: str, hypothesis: str):
    """Compute a simple unigram-precision BLEU-like score (0-1). Lightweight fallback when nltk/sacrebleu not available."""
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        ref_tokens = reference.split()
        hyp_tokens = hypothesis.split()
        if len(hyp_tokens) == 0:
            return 0.0
        # use smoothing for short sentences
        sc = SmoothingFunction().method1
        return float(sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=sc))
    except Exception:
        # fallback: unigram precision
        r = reference.split()
        h = hypothesis.split()
        if not h or not r:
            return 0.0
        rset = set(r)
        hits = sum(1 for tok in h if tok in rset)
        return float(hits / len(h))


def _rouge_l(reference: str, hypothesis: str):
    """Compute ROUGE-L F1 score (simple LCS-based)."""
    def lcs(a, b):
        # dynamic programming LCS length
        m, n = len(a), len(b)
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(m-1, -1, -1):
            for j in range(n-1, -1, -1):
                if a[i] == b[j]:
                    dp[i][j] = 1 + dp[i+1][j+1]
                else:
                    dp[i][j] = max(dp[i+1][j], dp[i][j+1])
        return dp[0][0]

    r_tokens = reference.split()
    h_tokens = hypothesis.split()
    if not r_tokens or not h_tokens:
        return 0.0
    lcs_len = lcs(r_tokens, h_tokens)
    prec = lcs_len / max(1, len(h_tokens))
    rec = lcs_len / max(1, len(r_tokens))
    if prec + rec == 0:
        return 0.0
    f1 = (2 * prec * rec) / (prec + rec)
    return float(f1)


def run_evaluation(index_dir: str, queries_file: str, k: int = 5, do_answer: bool = True, viz_out: str = None, clip_model: str = 'openai/clip-vit-base-patch32'):
    """Run evaluation using text FAISS index (search over chunks).

    Returns (results, text_metas, agg) where `results` is a list of per-query metrics,
    `text_metas` is the loaded chunk metadata (from metadata.json), and `agg` holds aggregated metrics.
    """
    text_metas = load_text_metadata(index_dir)

    # Try to load the FAISS index (used to reconstruct stored vectors for visualization / sims)
    try:
        faiss_index, _ = _load_index(index_dir)
    except Exception:
        faiss_index = None

    # Evaluate each query
    results = []
    with open(queries_file, 'r', encoding='utf-8') as f:
        queries = json.load(f)

    for qobj in queries:
        qtext = qobj.get('query')
        golds = qobj.get('golds', [])  # list of [pdf,page]
        gold_set = set((g[0], int(g[1])) for g in golds)
        gold_answer = qobj.get('gold_answer')

        # Text retrieval via FAISS text index (measure retrieval time)
        t0 = time.time()
        text_results = search(qtext, k=k, index_dir=index_dir)
        retrieval_time = time.time() - t0

        p_text = precision_at_k(text_results, gold_set, k)
        ndcg_text = ndcg_at_k(text_results, gold_set, k)

        # Compute cosine similarities between query and each retrieved chunk.
        sims = []
        qvec = None
        try:
            qvec = _embed_query(qtext)
        except Exception:
            try:
                qvec = _embed_text_with_clip([qtext], model_name=clip_model)
            except Exception:
                qvec = None

        # If we have faiss index and can reconstruct vectors, get chunk vectors
        retrieved_vecs = []
        if faiss_index is not None and qvec is not None:
            for r in text_results:
                idx = r.get('index')
                try:
                    v = faiss_index.reconstruct(int(idx))
                    v = np.array(v, dtype='float32').reshape(1, -1)
                    norms = np.linalg.norm(v, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    v = v / norms
                    retrieved_vecs.append(v)
                except Exception:
                    retrieved_vecs.append(None)

        # fallback: embed retrieved texts with CLIP text encoder if qvec present but no stored vectors
        if (not retrieved_vecs or all(v is None for v in retrieved_vecs)) and qvec is not None:
            texts = [ (r.get('text') or '')[:1000] for r in text_results ]
            try:
                vecs = _embed_text_with_clip(texts, model_name=clip_model)
                retrieved_vecs = [vecs[i:i+1] for i in range(len(text_results))]
            except Exception:
                retrieved_vecs = [None] * len(text_results)

        if qvec is not None:
            for v in retrieved_vecs:
                if v is None:
                    sims.append(None)
                else:
                    sim = float(np.dot(qvec.reshape(-1), v.reshape(-1)))
                    sims.append(sim)
        else:
            sims = [None] * len(text_results)

        # Optionally generate an answer using the LLM (measure answer time)
        answer_obj = None
        answer_time = None
        if do_answer:
            try:
                t0 = time.time()
                answer_obj = answer(qtext, k=k, index_dir=index_dir)
                answer_time = time.time() - t0
            except Exception as e:
                answer_obj = {'error': str(e)}
                answer_time = None

        # compute generative metrics. If `gold_answer` text not provided,
        # try to assemble a reference from the gold page(s) listed in `golds` by
        # reading the corresponding source files from `text_metas`.
        bleu_score = None
        rouge_l_score = None
        ref_text = gold_answer
        if not ref_text and golds:
            parts = []
            for g in golds:
                target_pdf, target_page = g[0], int(g[1])
                # find matching metadata entries
                for m in text_metas:
                    try:
                        m_pdf = m.get('pdf')
                        m_page = m.get('page')
                    except Exception:
                        continue
                    if m_pdf == target_pdf and (m_page == target_page or str(m_page) == str(target_page)):
                        sp = m.get('source_path')
                        start = m.get('start')
                        end = m.get('end')
                        if sp:
                            p = Path(sp)
                            if not p.exists():
                                # try relative to project root
                                p = Path('src') / sp
                            try:
                                txt = p.read_text(encoding='utf-8')
                                if isinstance(start, int) and isinstance(end, int):
                                    parts.append(txt[start:end])
                                else:
                                    parts.append(txt)
                            except Exception:
                                continue
            if parts:
                ref_text = '\n\n'.join(parts)

        if ref_text and answer_obj and isinstance(answer_obj, dict) and answer_obj.get('answer'):
            try:
                bleu_score = _simple_bleu(ref_text, answer_obj.get('answer'))
                rouge_l_score = _rouge_l(ref_text, answer_obj.get('answer'))
            except Exception:
                bleu_score = None
                rouge_l_score = None

        results.append({
            'query': qtext,
            'k': k,
            'precision_text_index': p_text,
            'ndcg_text_index': ndcg_text,
            'retrieval_time_sec': retrieval_time,
            'answer_time_sec': answer_time,
            'similarities': sims,
            'text_results': [ {'pdf': r['meta'].get('pdf'), 'page': r['meta'].get('page'), 'score': r.get('score'), 'snippet': (r.get('text') or '')[:300]} for r in text_results ],
            'answer': answer_obj,
            'gold_answer': gold_answer,
            'bleu': bleu_score,
            'rouge_l': rouge_l_score,
        })

    # Aggregated metrics
    agg = {}
    agg['mean_precision_at_k'] = float(sum(r['precision_text_index'] for r in results) / max(1, len(results)))
    agg['mean_ndcg_at_k'] = float(sum(r['ndcg_text_index'] for r in results) / max(1, len(results)))

    # Visualization: build embedding matrix for union of retrieved chunks across queries + query vectors
    if viz_out:
        emb_pts = []
        labels = []
        if faiss_index is not None:
            seen = set()
            for r in results:
                for tr in r['text_results']:
                    pdf = tr.get('pdf')
                    page = tr.get('page')
                    for ix, m in enumerate(text_metas):
                        if m.get('pdf') == pdf and str(m.get('page')) == str(page):
                            if ix in seen:
                                continue
                            seen.add(ix)
                            try:
                                v = faiss_index.reconstruct(int(ix))
                                v = np.array(v, dtype='float32')
                                norms = np.linalg.norm(v)
                                if norms == 0:
                                    continue
                                v = v / norms
                                emb_pts.append(v)
                                labels.append(f"{pdf}:{page}")
                            except Exception:
                                continue
                            break
        # also add query vectors
        for r in results:
            q = r['query']
            try:
                qv = _embed_query(q)
            except Exception:
                try:
                    qv = _embed_text_with_clip([q], model_name=clip_model)
                except Exception:
                    qv = None
            if qv is not None:
                qv = qv.reshape(-1)
                emb_pts.append(qv)
                labels.append(f"Q: {q[:60]}")

        if emb_pts:
            mat = np.vstack(emb_pts)
            if _HAS_UMAP:
                reducer = umap.UMAP(n_components=2, random_state=42)
                coords = reducer.fit_transform(mat)
            else:
                ts = TSNE(n_components=2, random_state=42, init='pca')
                coords = ts.fit_transform(mat)

            plt.figure(figsize=(12, 9))
            xs = coords[:, 0]
            ys = coords[:, 1]
            plt.scatter(xs, ys, s=20, alpha=0.8)
            for i, lab in enumerate(labels):
                if i % max(1, len(labels)//80) == 0:
                    plt.text(xs[i], ys[i], lab, fontsize=6)
            outp = Path(viz_out)
            outp.parent.mkdir(parents=True, exist_ok=True)
            plt.title('Text embedding visualization (retrieved chunks + queries)')
            plt.savefig(viz_out, dpi=200)
            plt.close()

    return results, text_metas, agg


# Visualization removed for text-only evaluation. Keep script focused on metrics.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index-dir', default='src/data/indexes')
    parser.add_argument('--queries', default='src/eval/sample_queries.json', help='JSON file with queries and golds')
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--out', default='outputs/eval_report.json')
    parser.add_argument('--viz-out', default='outputs/emb_viz.png')
    parser.add_argument('--clip-model', default='openai/clip-vit-base-patch32')
    args = parser.parse_args()

    qf = Path(args.queries)
    if not qf.exists():
        print('Queries file not found:', qf)
        print('Please create a JSON file with entries like:')
        print('[{"query":"financial summary 2023","golds":[["2__financials",5]]}]')
        return

    results, text_metas, agg = run_evaluation(args.index_dir, str(qf), k=args.k, do_answer=True, viz_out=args.viz_out, clip_model=args.clip_model)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    payload = {'results': results, 'metadata_count': len(text_metas), 'aggregates': agg}
    outp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print('Wrote evaluation results to', outp)
    if args.viz_out:
        print('Visualization saved to', args.viz_out)


if __name__ == '__main__':
    main()
