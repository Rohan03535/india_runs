"""
rank.py — Main ranking script. v2: Cross-encoder ensemble.

CONSTRAINTS (submission_spec.md):
  - <= 5 minutes wall-clock
  - <= 16 GB RAM, CPU only, NO network, <= 5 GB disk

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

Multi-stage pipeline:
  Stage 1 — LTR ensemble (XGBoost + LightGBM LambdaMART) — dominant signal
  Stage 2 — BM25 lexical recall blend
  Stage 3 — Cross-encoder scores (precomputed, loaded instantly from artifact)
  Stage 4 — Semantic similarity (BGE-small embeddings, if available)
  Stage 5 — Behavioral availability gate (multiplicative)
  Stage 6 — Honeypot floor, sort, top-100 CSV output
"""

import argparse
import csv
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

# Block network access at ranking time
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
    "learning to rank XGBoost LightGBM neural ranking cross-encoder bi-encoder "
    "information retrieval hybrid search dense retrieval NLP natural language "
    "recommendation engine collaborative filtering personalization "
    "MLOps model serving model training feature engineering"
)

# ---- Scoring weights (fallback if no LTR model) ----
W_EVIDENCE  = 0.55
W_COSINE    = 0.20
W_BM25      = 0.10
W_COMPANY   = 0.10
W_TRAJECTORY = 0.05


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='./data/candidates.jsonl')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--out', default='./submission.csv')
    parser.add_argument('--top-k', type=int, default=100)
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
    # 2. LTR ensemble (XGBoost + LightGBM)                               #
    # ------------------------------------------------------------------ #
    ltr_scores = None
    fm_path = arts / 'feature_matrix.npy'
    xgb_path = arts / 'ltr_model.json'
    lgb_path = arts / 'lgb_model.txt'

    if fm_path.exists():
        X = np.load(fm_path)

        from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict

        xgb_model = load_ltr_model(str(xgb_path)) if xgb_path.exists() else None
        lgb_model = load_lgb_model(str(lgb_path)) if lgb_path.exists() else None

        if xgb_model is not None or lgb_model is not None:
            print(f"LTR ensemble: XGBoost={'yes' if xgb_model else 'no'}, "
                  f"LightGBM={'yes' if lgb_model else 'no'}")
            ltr_raw = ensemble_predict(xgb_model, lgb_model, X)
            mn, mx = ltr_raw.min(), ltr_raw.max()
            if mx > mn:
                ltr_scores = (ltr_raw - mn) / (mx - mn)
            print(f"  LTR scores: min={ltr_scores.min():.3f} max={ltr_scores.max():.3f}")

    # ------------------------------------------------------------------ #
    # 3. Cross-encoder scores (precomputed)                               #
    # ------------------------------------------------------------------ #
    ce_scores = None
    ce_path = arts / 'ce_scores.npy'
    if ce_path.exists():
        ce_scores = np.load(ce_path)
        n_scored = (ce_scores > 0).sum()
        print(f"Cross-encoder: {n_scored:,} candidates scored")

    # ------------------------------------------------------------------ #
    # 4. BM25 recall (lexical exact-match signal)                        #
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
    # 5. Semantic similarity (dense retrieval or TF-IDF fallback)        #
    # ------------------------------------------------------------------ #
    cosine_sim_norm = None
    emb_path = arts / 'embeddings.npy'
    tfidf_path = arts / 'tfidf_scores.npy'

    if emb_path.exists():
        print("Loading BGE-small embeddings and encoding JD...")
        t3 = time.time()
        embeddings = np.load(emb_path)

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(arts / 'bge-small'), local_files_only=True)
        jd_vec = model.encode([JD_QUERY], normalize_embeddings=True,
                               convert_to_numpy=True)[0].astype(np.float32)

        cosine_sim = embeddings @ jd_vec
        cosine_sim_norm = ((cosine_sim + 1) / 2).astype(np.float32)
        print(f"  BGE semantic similarity done in {time.time()-t3:.1f}s")

    elif tfidf_path.exists():
        print("Loading TF-IDF similarity (BGE fallback)...")
        raw = np.load(tfidf_path)
        # Normalize to [0, 1]
        mn, mx = raw.min(), raw.max()
        if mx > mn:
            cosine_sim_norm = (raw - mn) / (mx - mn)
        else:
            cosine_sim_norm = np.full_like(raw, 0.5)
        cosine_sim_norm = cosine_sim_norm.astype(np.float32)
        print(f"  TF-IDF similarity loaded (max={raw.max():.4f})")
    else:
        print("INFO: No semantic signal found (run precompute_tfidf.py)")

    # ------------------------------------------------------------------ #
    # 6. Combine all signals                                              #
    # ------------------------------------------------------------------ #
    # Weight hierarchy:
    #   LTR ensemble  — learned optimal weights (dominant)
    #   Cross-encoder — human-judgment proxy (major boost for top-K)
    #   BM25          — lexical recall safety net
    #   Cosine        — semantic recall for paraphrase candidates
    #   Behavioral    — availability gate (multiplicative)

    if ltr_scores is not None:
        # LTR ensemble is the dominant signal — be conservative about blending
        combined = ltr_scores.copy()

        # Cross-encoder: major boost for top-K precision (when available)
        if ce_scores is not None:
            ce_fill = np.where(ce_scores > 0, ce_scores, 0.5)
            if bm25_scores is not None and cosine_sim_norm is not None:
                combined = 0.50 * combined + 0.35 * ce_fill + \
                           0.08 * bm25_scores + 0.07 * cosine_sim_norm
            elif bm25_scores is not None:
                combined = 0.55 * combined + 0.37 * ce_fill + 0.08 * bm25_scores
            elif cosine_sim_norm is not None:
                combined = 0.55 * combined + 0.35 * ce_fill + 0.10 * cosine_sim_norm
            else:
                combined = 0.60 * combined + 0.40 * ce_fill

        elif cosine_sim_norm is not None and bm25_scores is not None:
            # BGE + BM25 (no CE)
            combined = 0.82 * combined + 0.10 * cosine_sim_norm + 0.08 * bm25_scores

        elif cosine_sim_norm is not None:
            # BGE only — strong semantic signal
            combined = 0.85 * combined + 0.15 * cosine_sim_norm

        elif bm25_scores is not None:
            # BM25 only — small blend (doesn't always help)
            combined = 0.92 * combined + 0.08 * bm25_scores

        # else: pure LTR (no blending)

    else:
        # Fallback: interpretable weighted sum
        print("INFO: No LTR model — using hand-tuned weights")
        combined = W_EVIDENCE * evidence_scores

        if cosine_sim_norm is not None:
            combined += W_COSINE * cosine_sim_norm
        else:
            combined += W_COSINE * 0.5

        if bm25_scores is not None:
            combined += W_BM25 * bm25_scores
        else:
            combined += W_BM25 * 0.3

        co_norm = np.clip((company_scores - 0.1) / 0.8, 0, 1)
        tr_norm = trajectory_scores
        combined += W_COMPANY * co_norm + W_TRAJECTORY * tr_norm

    # Apply behavioral gate multiplicatively
    combined = combined * behavioral_mults

    # ------------------------------------------------------------------ #
    # 7. Kill honeypots                                                   #
    # ------------------------------------------------------------------ #
    combined[honeypot_flags] = 0.0

    # ------------------------------------------------------------------ #
    # 8. Sort with tie-break (score desc, candidate_id asc)              #
    # ------------------------------------------------------------------ #
    print(f"Selecting top {args.top_k}...")
    rounded = np.round(combined, 4)
    sort_keys = [(-rounded[i], candidate_ids[i]) for i in range(N)]
    ranked_indices = sorted(range(N), key=lambda i: sort_keys[i])
    top_indices = ranked_indices[:args.top_k]

    top_rounded = rounded[np.array(top_indices)]
    assert all(top_rounded[i] >= top_rounded[i+1]
               for i in range(len(top_rounded)-1)), "Score ordering violated!"

    print(f"  Top score: {top_rounded[0]:.4f}, rank-{args.top_k} score: {top_rounded[-1]:.4f}")

    # ------------------------------------------------------------------ #
    # 9. Generate reasoning and write CSV                                 #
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
        co = float(company_scores[idx])
        tr = float(trajectory_scores[idx])

        reasoning = generate_reasoning(feats, ev, beh, rank_pos, csim, co, tr)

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
    print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.2f} min)")
    print(f"Honeypots in top {args.top_k}: {honeypots_in_top}")
    print(f"Output: {args.out}")

    if elapsed > 300:
        print("WARNING: runtime exceeded 5 minutes!")


if __name__ == '__main__':
    main()
