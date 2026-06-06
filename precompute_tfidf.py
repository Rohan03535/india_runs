"""
precompute_tfidf.py — Fast TF-IDF semantic similarity as embedding fallback.

When BGE embeddings aren't available (takes 9+ hrs on CPU), TF-IDF provides
a fast semantic signal that captures the vocabulary overlap between candidate
prose and the JD. Not as good as dense embeddings but much better than nothing.

Runtime: ~30-60 seconds for 100K candidates.
Saves: artifacts/tfidf_scores.npy

Usage:
    python precompute_tfidf.py
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'

# JD text for TF-IDF similarity
JD_TEXT = """
learning to rank ranking retrieval information retrieval search engine
elasticsearch opensearch bm25 lucene inverted index
recommendation recommender system collaborative filtering matrix factorization
two tower embedding vector database faiss pinecone qdrant milvus
NDCG MRR MAP evaluation framework offline online A/B test experimentation
dense retrieval hybrid search bi-encoder cross-encoder neural ranking
XGBoost LightGBM gradient boosting random forest
machine learning deep learning NLP natural language processing
production deployment shipped real users at scale python pytorch tensorflow
senior AI engineer applied ML product company
candidate generation content ranking personalization
position bias click through rate user engagement
pre-LLM ML experience data science statistics features
"""


def main():
    out_path = ARTIFACTS / 'tfidf_scores.npy'
    if out_path.exists():
        print(f"{out_path} already exists. Delete to recompute.")
        return

    # Load candidate ordering
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    n = len(candidate_ids)
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    print(f"  {n:,} candidates")

    # Load features (has career_prose)
    print("Loading features...")
    with open(ARTIFACTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)

    prose_list = [feats.get('career_prose', '') for feats in all_features]
    print(f"  Avg prose length: {sum(len(p) for p in prose_list) // n} chars")

    # Build TF-IDF matrix
    print("\nBuilding TF-IDF vectorizer...")
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),          # unigrams + bigrams
        min_df=3,                     # ignore very rare terms
        max_df=0.85,                  # ignore very common terms
        sublinear_tf=True,            # log(1 + tf) smoothing
        strip_accents='unicode',
        lowercase=True,
    )

    # Fit on candidate prose + JD
    print("Fitting TF-IDF on corpus...")
    all_texts = prose_list + [JD_TEXT]
    vectorizer.fit(all_texts)
    print(f"  Vocabulary size: {len(vectorizer.vocabulary_):,}")

    # Transform candidates
    print("Transforming 100K candidates...")
    cand_matrix = vectorizer.transform(prose_list)

    # Transform JD
    jd_vec = vectorizer.transform([JD_TEXT])

    # Cosine similarity
    print("Computing cosine similarity...")
    from sklearn.metrics.pairwise import cosine_similarity
    scores = cosine_similarity(cand_matrix, jd_vec).flatten().astype(np.float32)

    print(f"  Score range: {scores.min():.4f} - {scores.max():.4f}")
    print(f"  High similarity (>0.2): {(scores > 0.2).sum():,}")

    np.save(out_path, scores)
    print(f"\nSaved tfidf_scores.npy: shape={scores.shape}, "
          f"size={scores.nbytes/1e6:.1f} MB")

    # Top 10 sanity check
    top10_idx = np.argsort(scores)[::-1][:10]
    print("\nTop 10 by TF-IDF similarity:")
    for i, idx in enumerate(top10_idx, 1):
        print(f"  {i:2}. {candidate_ids[idx]}  score={scores[idx]:.4f}")


if __name__ == '__main__':
    main()
