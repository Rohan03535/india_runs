"""
Cross-encoder reranking module.

Uses BAAI/bge-reranker-base to score (JD text, candidate prose) pairs.
Cross-encoders are the closest approximation to human relevance judgment
because they read the full pair together (not independently like bi-encoders).

This module is for OFFLINE precompute only. Scores are saved as artifacts
and loaded instantly at ranking time — no model inference at rank time.

Architecture:
  offline: load top 10K from LTR → cross-encoder scores → save ce_scores.npy
  online:  load ce_scores.npy (instant) → blend with LTR in rank.py
"""

# JD text for cross-encoder — structured as a relevance query
CE_JD_TEXT = """Senior AI Engineer — Ranking, Retrieval & Recommendation Systems

Required experience:
- Learning-to-rank (LTR) systems: NDCG, MRR, MAP, DCG evaluation metrics
- Information retrieval: Elasticsearch, OpenSearch, BM25, Lucene, inverted index
- Dense retrieval and hybrid search: bi-encoder, cross-encoder, FAISS, ANN
- Recommendation systems: collaborative filtering, two-tower models, matrix factorization
- Vector databases: Pinecone, Qdrant, Milvus, Weaviate, pgvector
- Production ML deployment at scale — shipped to real users, measurable business impact
- Pre-2022 ML experience: XGBoost, LightGBM, gradient boosting, neural ranking
- Offline-to-online correlation, A/B testing, experimentation framework
- Applied ML at product companies — NOT consulting/IT services (TCS/Infosys/Wipro disqualified)

Preferred: 5-9 years experience. Based in India (Bangalore, Hyderabad, Pune, Delhi, Mumbai).
Strong preference for candidates from companies like Swiggy, Flipkart, Amazon, Google, Zomato,
ShareChat, Meesho, PhonePe, Razorpay, Niramai, Sarvam with hands-on shipped systems."""


def load_cross_encoder(model_dir: str):
    """Load cross-encoder from local directory (offline, no network)."""
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder(model_dir, max_length=512, local_files_only=True)
        return model
    except Exception as e:
        print(f"CrossEncoder load failed: {e}")
        return None


def download_cross_encoder(save_dir: str, model_name: str = 'BAAI/bge-reranker-base'):
    """Download cross-encoder model (online precompute phase only)."""
    try:
        from sentence_transformers import CrossEncoder
        print(f"Downloading {model_name}...")
        model = CrossEncoder(model_name, max_length=512)
        model.save(save_dir)
        print(f"Saved to {save_dir}")
        return model
    except Exception as e:
        print(f"Failed to download {model_name}: {e}")
        # Fallback to smaller model
        try:
            fallback = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
            print(f"Trying fallback: {fallback}")
            model = CrossEncoder(fallback, max_length=512)
            model.save(save_dir)
            print(f"Saved fallback model to {save_dir}")
            return model
        except Exception as e2:
            print(f"Fallback also failed: {e2}")
            return None


def score_candidates_with_cross_encoder(
    model,
    candidate_prose_list: list,
    batch_size: int = 64,
    show_progress: bool = True,
) -> list:
    """
    Score list of candidate prose strings against CE_JD_TEXT.

    Returns list of float scores (higher = more relevant).
    """
    pairs = [(CE_JD_TEXT, prose) for prose in candidate_prose_list]

    if show_progress:
        from tqdm import tqdm
        scores = []
        for i in tqdm(range(0, len(pairs), batch_size), desc='Cross-encoder scoring'):
            batch = pairs[i:i + batch_size]
            batch_scores = model.predict(batch, show_progress_bar=False)
            scores.extend(batch_scores.tolist())
    else:
        scores = model.predict(pairs, batch_size=batch_size,
                               show_progress_bar=False).tolist()

    return scores


def normalize_ce_scores(scores: list) -> 'np.ndarray':
    """Normalize cross-encoder scores to [0, 1] using sigmoid."""
    import numpy as np
    arr = np.array(scores, dtype=np.float32)
    # Cross-encoder outputs are logits — sigmoid maps to probability
    return 1.0 / (1.0 + np.exp(-arr))
