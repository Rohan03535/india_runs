"""
BM25 lexical recall — catches exact keyword matches that embeddings miss.

Used in the recall stage to complement dense retrieval (BGE-small).
The two signals are fused with Reciprocal Rank Fusion (RRF).

Why BM25 matters here:
- Dense embeddings capture semantics but miss exact abbreviations like
  "NDCG", "MRR", "LTR", "A/B test" that are critical JD signals
- BM25 anchors on these exact terms
- RRF fusion is robust and needs no tuning
"""

import re
import pickle
from pathlib import Path
from typing import List, Tuple
import numpy as np


# JD-derived query terms — the exact signals that matter
JD_QUERY_TERMS = [
    # Core ML ranking/retrieval domain
    "ranking", "ranker", "retrieval", "search", "recommendation", "recsys",
    "learning to rank", "LTR", "NDCG", "MRR", "MAP",
    # Technical stack
    "embedding", "vector", "FAISS", "elasticsearch", "opensearch",
    "Pinecone", "Qdrant", "Milvus", "Weaviate",
    # Production signals
    "deployed", "production", "shipped", "at scale",
    # Evaluation
    "A/B test", "offline", "online", "evaluation framework",
    "offline-online", "position bias",
    # ML methods
    "XGBoost", "LightGBM", "neural ranking", "cross-encoder", "bi-encoder",
    "collaborative filtering", "matrix factorization",
    # Python/engineering
    "Python", "PyTorch", "TensorFlow",
]


def _tokenize(text: str) -> List[str]:
    """Simple tokenizer: lowercase, split on non-alphanumeric."""
    tokens = re.findall(r'[a-zA-Z0-9]+', text.lower())
    return tokens


def build_bm25_index(career_prose_list: List[str],
                     save_path: str = './artifacts/bm25_index.pkl') -> object:
    """
    Build and save BM25 index over all candidate career prose.
    """
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        raise ImportError("pip install rank-bm25")

    print(f"Building BM25 index over {len(career_prose_list):,} documents...")
    tokenized = [_tokenize(text) for text in career_prose_list]
    bm25 = BM25Okapi(tokenized)

    with open(save_path, 'wb') as f:
        pickle.dump(bm25, f, protocol=4)
    print(f"BM25 index saved to {save_path}")
    return bm25


def load_bm25_index(path: str = './artifacts/bm25_index.pkl'):
    """Load saved BM25 index."""
    if not Path(path).exists():
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def bm25_query(bm25, query_terms: List[str] = None) -> np.ndarray:
    """
    Score all candidates against the JD query terms.
    Returns raw BM25 scores (N,) — higher is better.
    """
    if query_terms is None:
        query_terms = JD_QUERY_TERMS
    tokenized_query = _tokenize(' '.join(query_terms))
    scores = bm25.get_scores(tokenized_query)
    return np.array(scores, dtype=np.float32)


def reciprocal_rank_fusion(
    *score_arrays: np.ndarray,
    k: int = 60,
    weights: List[float] = None,
) -> np.ndarray:
    """
    Reciprocal Rank Fusion (RRF) across multiple ranked lists.

    RRF(d) = sum_r( 1 / (k + rank_r(d)) )

    This is rank-based, so absolute score values don't matter.
    No tuning needed. Robust to very different score scales.

    Args:
        *score_arrays: N-length arrays, higher = better
        k: constant (60 is standard)
        weights: optional per-signal weights (default: equal)
    Returns:
        fused_scores: (N,) array, higher = better
    """
    n = len(score_arrays[0])
    if weights is None:
        weights = [1.0] * len(score_arrays)

    fused = np.zeros(n, dtype=np.float64)

    for scores, w in zip(score_arrays, weights):
        # Rank candidates (lower rank = better = higher score)
        order = np.argsort(scores)[::-1]   # descending score → ascending rank
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1)  # rank 1 = best
        fused += w / (k + ranks)

    return fused.astype(np.float32)


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]."""
    mn, mx = scores.min(), scores.max()
    if mx - mn < 1e-9:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)
