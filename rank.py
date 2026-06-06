"""
rank.py — Main ranking script.

CONSTRAINTS (submission_spec.md):
  - <= 5 minutes wall-clock
  - <= 16 GB RAM, CPU only, NO network, <= 5 GB disk

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

Scoring pipeline (all signals precomputed — no network at rank time):

  evidence_score   (0.65) — JD-rule-based evidence from career prose
  cosine_sim       (0.35) — BGE-small semantic similarity to JD
  bm25_score        bonus — lexical exact-match recall
  behavioral_mult   gate  — availability multiplier

  If LTR model exists, uses it instead of the hand-tuned weighted sum.
  Always falls back gracefully if any artifact is missing.
"""

import argparse
import csv
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

# Block network access
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

sys.path.insert(0, str(Path(__file__).parent))
from src.reasoning import generate_reasoning

# ---- JD query for semantic embedding ----
JD_QUERY = (
    "Senior AI engineer machine learning ranking retrieval recommendation system "
    "embeddings vector database FAISS Elasticsearch search infrastructure "
    "NDCG MRR MAP evaluation framework offline online A/B testing "
    "production deployment real users at scale Python applied ML product company "
    "learning to rank XGBoost neural ranking cross-encoder bi-encoder "
    "information retrieval hybrid search dense retrieval NLP natural language "
    "recommendation engine collaborative filtering personalization "
    "MLOps model serving model training feature engineering"
)

# ---- Scoring weights ----
W_EVIDENCE  = 0.55   # Rule-based evidence score (dominant)
W_COSINE    = 0.25   # Semantic similarity (recall)
W_BM25      = 0.10   # Lexical recall (exact keywords)
W_COMPANY   = 0.05   # Company quality
W_TRAJECTORY = 0.05  # Career trajectory


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='./data/candidates.jsonl')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--out', default='./submission.csv')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--use-ltr', action='store_true',
                        help='Use LTR model if available (default: auto-detect)')
    args = parser.parse_args()

    arts = Path(args.artifacts)

    # ------------------------------------------------------------------ #
    # 1. Load precomputed artifacts                                        #
    # ------------------------------------------------------------------ #
    print("Loading artifacts...")
    t1 = time.time()

    with open(arts / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(arts / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)

    evidence_scores   = np.load(arts / 'evidence_scores.npy')
    behavioral_mults  = np.load(arts / 'behavioral_mults.npy')
    honeypot_flags    = np.load(arts / 'honeypot_flags.npy')
    company_scores    = np.load(arts / 'company_scores.npy') \
                        if (arts / 'company_scores.npy').exists() \
                        else np.full(len(candidate_ids), 0.5, dtype=np.float32)
    trajectory_scores = np.load(arts / 'trajectory_scores.npy') \
                        if (arts / 'trajectory_scores.npy').exists() \
                        else np.full(len(candidate_ids), 0.5, dtype=np.float32)

    N = len(candidate_ids)
    print(f"  Loaded {N:,} candidates in {time.time()-t1:.1f}s")
    print(f"  Honeypots: {honeypot_flags.sum()}")
    print(f"  High evidence (>0.3): {(evidence_scores > 0.3).sum():,}")

    # ------------------------------------------------------------------ #
    # 2. Try LTR model first (best quality)                               #
    # ------------------------------------------------------------------ #
    ltr_scores = None
    ltr_path = arts / 'ltr_model.json'
    feature_matrix_path = arts / 'feature_matrix.npy'

    if ltr_path.exists() and feature_matrix_path.exists():
        print("Loading LTR model...")
        from src.ltr import load_ltr_model
        ltr_model = load_ltr_model(str(ltr_path))
        if ltr_model is not None:
            X = np.load(feature_matrix_path)
            ltr_scores = ltr_model.predict(X).astype(np.float32)
            # Normalize to [0, 1]
            mn, mx = ltr_scores.min(), ltr_scores.max()
            if mx > mn:
                ltr_scores = (ltr_scores - mn) / (mx - mn)
            print(f"  LTR scores loaded (min={ltr_scores.min():.3f}, max={ltr_scores.max():.3f})")

    # ------------------------------------------------------------------ #
    # 3. BM25 recall (lexical exact-match signal)                         #
    # ------------------------------------------------------------------ #
    bm25_scores = None
    bm25_path = arts / 'bm25_index.pkl'
    if bm25_path.exists():
        print("Querying BM25 index...")
        t2 = time.time()
        from src.bm25_recall import load_bm25_index, bm25_query, normalize_scores
        bm25 = load_bm25_index(str(bm25_path))
        if bm25 is not None:
            raw_bm25 = bm25_query(bm25)
            bm25_scores = normalize_scores(raw_bm25)
            print(f"  BM25 done in {time.time()-t2:.1f}s")

    # ------------------------------------------------------------------ #
    # 4. Semantic similarity (dense retrieval)                            #
    # ------------------------------------------------------------------ #
    cosine_sim_norm = None
    emb_path = arts / 'embeddings.npy'
    if emb_path.exists():
        print("Loading embeddings and encoding JD...")
        t3 = time.time()
        embeddings = np.load(emb_path)

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(arts / 'bge-small'), local_files_only=True)
        jd_vec = model.encode([JD_QUERY], normalize_embeddings=True,
                               convert_to_numpy=True)[0].astype(np.float32)

        cosine_sim = embeddings @ jd_vec
        cosine_sim_norm = ((cosine_sim + 1) / 2).astype(np.float32)
        print(f"  Semantic similarity done in {time.time()-t3:.1f}s")
    else:
        print("WARNING: embeddings.npy not found — skipping semantic signal")

    # ------------------------------------------------------------------ #
    # 5. Combine signals into final score                                 #
    # ------------------------------------------------------------------ #
    if ltr_scores is not None:
        # LTR model learned optimal weights — use it with behavioral gate
        print("Using LTR model for ranking...")
        combined = ltr_scores * behavioral_mults
        # Still blend in cosine if available (for recall of edge cases)
        if cosine_sim_norm is not None:
            combined = 0.85 * combined + 0.15 * cosine_sim_norm
    else:
        # Interpretable weighted combination
        print("Using interpretable evidence scoring...")
        combined = W_EVIDENCE * evidence_scores

        if cosine_sim_norm is not None:
            combined += W_COSINE * cosine_sim_norm
        else:
            combined += W_COSINE * 0.5  # neutral fill

        if bm25_scores is not None:
            combined += W_BM25 * bm25_scores
        else:
            combined += W_BM25 * 0.3

        # Normalize company and trajectory scores for contribution
        co_norm = (company_scores - 0.1) / 0.8   # 0.1→0, 0.9→1
        tr_norm = trajectory_scores                # already [0,1]
        combined += W_COMPANY * np.clip(co_norm, 0, 1)
        combined += W_TRAJECTORY * tr_norm

        combined *= behavioral_mults

    # ------------------------------------------------------------------ #
    # 6. Kill honeypots                                                   #
    # ------------------------------------------------------------------ #
    combined[honeypot_flags] = 0.0

    # ------------------------------------------------------------------ #
    # 7. Sort with tie-break (rounded score desc, candidate_id asc)      #
    # ------------------------------------------------------------------ #
    print(f"Selecting top {args.top_k}...")
    rounded = np.round(combined, 4)
    sort_keys = [(-rounded[i], candidate_ids[i]) for i in range(N)]
    ranked_indices = sorted(range(N), key=lambda i: sort_keys[i])
    top_indices = ranked_indices[:args.top_k]

    # Verify
    top_rounded = rounded[np.array(top_indices)]
    assert all(top_rounded[i] >= top_rounded[i+1]
               for i in range(len(top_rounded)-1)), "Score ordering violated!"

    print(f"  Top score: {top_rounded[0]:.4f}, rank-100 score: {top_rounded[-1]:.4f}")

    # ------------------------------------------------------------------ #
    # 8. Generate reasoning and write CSV                                 #
    # ------------------------------------------------------------------ #
    print("Generating reasoning and writing CSV...")
    rows = []
    for rank_pos, idx in enumerate(top_indices, start=1):
        cid = candidate_ids[idx]
        score = float(combined[idx])
        feats = all_features[idx]
        beh = float(behavioral_mults[idx])
        ev = float(evidence_scores[idx])
        csim = float(cosine_sim_norm[idx]) if cosine_sim_norm is not None else 0.5

        reasoning = generate_reasoning(feats, ev, beh, rank_pos, csim)

        rows.append({
            'candidate_id': cid,
            'rank': rank_pos,
            'score': round(score, 4),
            'reasoning': reasoning,
        })

    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.time() - t0
    honeypots_in_top = sum(1 for idx in top_indices if honeypot_flags[idx])
    print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Honeypots in top {args.top_k}: {honeypots_in_top}")
    print(f"Output: {args.out}")

    if elapsed > 300:
        print("WARNING: runtime exceeded 5 minutes!")


if __name__ == '__main__':
    main()
