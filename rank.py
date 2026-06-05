"""
rank.py — main ranking script.

CONSTRAINTS (per submission_spec.md):
  - ≤ 5 minutes wall-clock
  - ≤ 16 GB RAM
  - CPU only
  - NO network calls (no external APIs)
  - ≤ 5 GB disk

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

All heavy work is in precompute.py. This script just:
  1. Loads precomputed artifacts (numpy arrays)
  2. Encodes the JD once with the local BGE-small model
  3. Computes cosine similarity (vectorized, fast)
  4. Combines evidence score + cosine sim + behavioral multiplier
  5. Kills honeypots
  6. Writes top-100 CSV with reasoning
"""

import argparse
import csv
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

# Block all network access before loading anything
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['NO_PROXY'] = '*'

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.reasoning import generate_reasoning


# ---------------------------------------------------------------------------
# JD query — a "positive query" derived from the JD's must-haves.
# We do NOT include the disqualifier language because that would pull the
# embedding toward candidates we want to exclude.
# ---------------------------------------------------------------------------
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

# Mixing weights for final score
ALPHA = 0.65   # evidence score weight (rule-based, domain-specific)
BETA  = 0.35   # cosine similarity weight (semantic recall)


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='./data/candidates.jsonl',
                        help='Path to candidates.jsonl (used only to verify IDs)')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--out', default='./submission.csv')
    parser.add_argument('--top-k', type=int, default=100)
    args = parser.parse_args()

    artifacts = Path(args.artifacts)

    # ------------------------------------------------------------------ #
    # 1. Load precomputed artifacts                                        #
    # ------------------------------------------------------------------ #
    print("Loading artifacts...")
    t1 = time.time()

    with open(artifacts / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(artifacts / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)

    evidence_scores = np.load(artifacts / 'evidence_scores.npy')
    behavioral_mults = np.load(artifacts / 'behavioral_mults.npy')
    honeypot_flags = np.load(artifacts / 'honeypot_flags.npy')

    N = len(candidate_ids)
    print(f"  Loaded {N:,} candidates in {time.time()-t1:.1f}s")
    print(f"  Honeypots: {honeypot_flags.sum()}")
    print(f"  High evidence (>0.3): {(evidence_scores > 0.3).sum():,}")

    # ------------------------------------------------------------------ #
    # 2. Semantic similarity (optional — if embeddings available)        #
    # ------------------------------------------------------------------ #
    emb_path = artifacts / 'embeddings.npy'
    if emb_path.exists():
        print("Loading precomputed embeddings...")
        embeddings = np.load(emb_path)

        print("Encoding JD query...")
        t2 = time.time()
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(artifacts / 'bge-small'), local_files_only=True)
        jd_vec = model.encode([JD_QUERY], normalize_embeddings=True, convert_to_numpy=True)[0]
        jd_vec = jd_vec.astype(np.float32)
        print(f"  JD encoded in {time.time()-t2:.1f}s")

        cosine_sim = embeddings @ jd_vec   # shape (N,), range [-1, 1]
        cosine_sim_norm = (cosine_sim + 1) / 2
        alpha, beta = ALPHA, BETA
        print(f"  Using hybrid scoring: {alpha:.0%} evidence + {beta:.0%} semantic")
    else:
        print("WARNING: embeddings.npy not found — using evidence-only scoring")
        cosine_sim_norm = np.full(N, 0.5, dtype=np.float32)
        alpha, beta = 1.0, 0.0
        print("  Using evidence-only scoring (alpha=1.0, beta=0.0)")

    # ------------------------------------------------------------------ #
    # 4. Combined score                                                   #
    # Evidence score: captures explicit JD rules (the "right" signal)    #
    # Cosine sim:     semantic recall (finds hidden gems)                 #
    # Behavioral:     availability gate (multiplicative)                  #
    # ------------------------------------------------------------------ #
    combined = (alpha * evidence_scores + beta * cosine_sim_norm) * behavioral_mults

    # Kill honeypots — force to the floor
    combined[honeypot_flags] = 0.0

    # ------------------------------------------------------------------ #
    # 5. Select top-K and generate output                                 #
    # ------------------------------------------------------------------ #
    print(f"Selecting top {args.top_k}...")
    t4 = time.time()

    # Sort descending by combined score, break ties by candidate_id ascending.
    # CRITICAL: sort on ROUNDED score (4 decimals) to match validator tie-break check.
    rounded = np.round(combined, 4)
    sort_keys = [(-rounded[i], candidate_ids[i]) for i in range(N)]
    ranked_indices = sorted(range(N), key=lambda i: sort_keys[i])
    top_indices = ranked_indices[:args.top_k]

    # Verify rounded scores are non-increasing (validator checks rounded values)
    top_scores_raw = combined[np.array(top_indices)]
    top_scores_rounded = np.round(top_scores_raw, 4)
    assert all(top_scores_rounded[i] >= top_scores_rounded[i+1]
               for i in range(len(top_scores_rounded)-1)), "Score ordering violated"

    print(f"  Top score: {top_scores_rounded[0]:.4f}, rank-100 score: {top_scores_rounded[-1]:.4f}")

    rows = []
    for rank_pos, idx in enumerate(top_indices, start=1):
        cid = candidate_ids[idx]
        score = float(combined[idx])
        feats = all_features[idx]
        beh = float(behavioral_mults[idx])
        ev = float(evidence_scores[idx])
        csim = float(cosine_sim_norm[idx])

        reasoning = generate_reasoning(feats, ev, beh, rank_pos, csim)

        rows.append({
            'candidate_id': cid,
            'rank': rank_pos,
            'score': round(score, 4),
            'reasoning': reasoning,
        })

    print(f"  Generated {len(rows)} rows in {time.time()-t4:.2f}s")

    # ------------------------------------------------------------------ #
    # 6. Write CSV                                                        #
    # ------------------------------------------------------------------ #
    print(f"Writing {args.out}...")
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
        writer.writeheader()
        writer.writerows(rows)

    # Quick validation
    scores_list = [r['score'] for r in rows]
    is_valid = all(scores_list[i] >= scores_list[i+1] - 1e-5
                   for i in range(len(scores_list)-1))

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Scores non-increasing: {is_valid}")
    print(f"Honeypots in top 100: {sum(1 for idx in top_indices if honeypot_flags[idx])}")
    print(f"Output: {args.out}")


if __name__ == '__main__':
    main()
