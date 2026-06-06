"""
precompute_cross_encoder.py — Offline precomputation of cross-encoder scores.

Cross-encoder reads (JD text, candidate prose) together to produce a relevance
score. This is the closest approximation to human judgment — it's what a
recruiter does when they read a JD and a profile side-by-side.

Strategy:
  1. Get initial ranking via LTR+BM25 (fast, ~15 sec)
  2. Take top 10,000 candidates from that ranking
  3. Run cross-encoder on those 10K → 20-40 minutes on CPU
  4. Save scores as ce_scores.npy (N-length array, 0 for non-top-10K)
  5. rank.py loads ce_scores.npy in ~0.1 sec — no model needed at rank time

Usage:
    # Downloads model (~1GB) and scores top 10K candidates
    python precompute_cross_encoder.py

    # Use already-downloaded model (skip download)
    python precompute_cross_encoder.py --no-download

    # Score fewer candidates (faster, lower quality)
    python precompute_cross_encoder.py --top-k 5000
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'
CE_MODEL_DIR = str(ARTIFACTS / 'ce-model')

# Block network at ranking time — but this script IS the network-using precompute
os.environ.setdefault('HF_HUB_OFFLINE', '0')


def get_initial_ranking(n_top: int = 10000) -> list:
    """Get top-N candidate IDs from LTR+BM25 initial ranking."""
    print("Loading artifacts for initial LTR ranking...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(ARTIFACTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)

    evidence_scores = np.load(ARTIFACTS / 'evidence_scores.npy')
    behavioral_mults = np.load(ARTIFACTS / 'behavioral_mults.npy')
    honeypot_flags = np.load(ARTIFACTS / 'honeypot_flags.npy')

    company_scores = np.load(ARTIFACTS / 'company_scores.npy') \
        if (ARTIFACTS / 'company_scores.npy').exists() \
        else np.full(len(candidate_ids), 0.5, dtype=np.float32)

    trajectory_scores = np.load(ARTIFACTS / 'trajectory_scores.npy') \
        if (ARTIFACTS / 'trajectory_scores.npy').exists() \
        else np.full(len(candidate_ids), 0.5, dtype=np.float32)

    N = len(candidate_ids)

    # Try LTR model
    ltr_scores = None
    ltr_path = ARTIFACTS / 'ltr_model.json'
    fm_path = ARTIFACTS / 'feature_matrix.npy'

    if ltr_path.exists() and fm_path.exists():
        print("  Using LTR model for initial ranking...")
        try:
            from src.ltr import load_ltr_model
            model = load_ltr_model(str(ltr_path))
            if model:
                X = np.load(fm_path)
                raw = model.predict(X).astype(np.float32)
                mn, mx = raw.min(), raw.max()
                if mx > mn:
                    ltr_scores = (raw - mn) / (mx - mn)
        except Exception as e:
            print(f"  LTR failed: {e}")

    # Try LGB model
    lgb_scores = None
    lgb_path = ARTIFACTS / 'lgb_model.txt'
    if lgb_path.exists() and fm_path.exists():
        try:
            from src.ltr import load_lgb_model
            lgb = load_lgb_model(str(lgb_path))
            if lgb:
                X = np.load(fm_path)
                raw = lgb.predict(X).astype(np.float32)
                mn, mx = raw.min(), raw.max()
                if mx > mn:
                    lgb_scores = (raw - mn) / (mx - mn)
        except Exception as e:
            print(f"  LGB failed: {e}")

    # BM25 scores
    bm25_scores = None
    bm25_path = ARTIFACTS / 'bm25_index.pkl'
    if bm25_path.exists():
        try:
            from src.bm25_recall import load_bm25_index, bm25_query, normalize_scores
            bm25 = load_bm25_index(str(bm25_path))
            if bm25:
                bm25_scores = normalize_scores(bm25_query(bm25))
        except Exception as e:
            print(f"  BM25 failed: {e}")

    # Combine for initial ranking
    if ltr_scores is not None and lgb_scores is not None:
        combined = (0.55 * ltr_scores + 0.45 * lgb_scores)
    elif ltr_scores is not None:
        combined = ltr_scores
    else:
        combined = evidence_scores.copy()

    if bm25_scores is not None:
        combined = 0.88 * combined + 0.12 * bm25_scores

    combined *= behavioral_mults
    combined[honeypot_flags] = 0.0

    # Sort and get top-N indices
    top_indices = np.argsort(combined)[::-1][:n_top]
    top_ids = [candidate_ids[i] for i in top_indices]
    print(f"  Top {n_top} candidates selected (score range: "
          f"{combined[top_indices[0]]:.3f} - {combined[top_indices[-1]]:.4f})")
    return top_ids


def build_prose_map(candidate_ids_to_fetch: set) -> dict:
    """Load career prose for specified candidate IDs."""
    print(f"Loading prose for {len(candidate_ids_to_fetch):,} candidates...")
    prose_map = {}
    with open(DATA_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cand = json.loads(line)
            cid = cand['candidate_id']
            if cid not in candidate_ids_to_fetch:
                continue
            profile = cand['profile']
            parts = []
            if profile.get('headline'):
                parts.append(profile['headline'])
            if profile.get('summary'):
                parts.append(profile['summary'][:600])
            for role in cand.get('career_history', [])[:4]:  # top 4 roles
                desc = role.get('description', '')
                title = role.get('title', '')
                company = role.get('company', '')
                if title:
                    parts.append(f"{title} at {company}:" if company else title)
                if desc:
                    parts.append(desc[:400])
            prose_map[cid] = ' '.join(parts)[:2000]  # cap at 2000 chars
    return prose_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top-k', type=int, default=10000,
                        help='Number of top candidates to cross-encode')
    parser.add_argument('--no-download', action='store_true',
                        help='Skip download, use existing model in artifacts/ce-model/')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()

    ce_out = ARTIFACTS / 'ce_scores.npy'

    # Load candidate ordering
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        all_candidate_ids = pickle.load(f)
    N = len(all_candidate_ids)
    id_to_idx = {cid: i for i, cid in enumerate(all_candidate_ids)}

    # Step 1: Get initial top-K ranking
    top_ids = get_initial_ranking(n_top=args.top_k)

    # Step 2: Load/download cross-encoder model
    from src.cross_encoder import download_cross_encoder, load_cross_encoder

    if Path(CE_MODEL_DIR).exists() and args.no_download:
        print(f"Loading existing model from {CE_MODEL_DIR}...")
        model = load_cross_encoder(CE_MODEL_DIR)
    else:
        model = load_cross_encoder(CE_MODEL_DIR)
        if model is None:
            model = download_cross_encoder(CE_MODEL_DIR)

    if model is None:
        print("ERROR: Could not load or download cross-encoder model.")
        print("Run: pip install sentence-transformers")
        sys.exit(1)

    # Step 3: Build prose for top-K
    top_ids_set = set(top_ids)
    prose_map = build_prose_map(top_ids_set)

    # Step 4: Score with cross-encoder
    print(f"\nRunning cross-encoder on {len(top_ids):,} candidates...")
    print(f"  Batch size: {args.batch_size}")
    print("  Estimated time: ~20-40 minutes on CPU")

    from src.cross_encoder import score_candidates_with_cross_encoder, normalize_ce_scores

    prose_list = [prose_map.get(cid, '') for cid in top_ids]
    raw_scores = score_candidates_with_cross_encoder(model, prose_list,
                                                      batch_size=args.batch_size)
    ce_norm = normalize_ce_scores(raw_scores)

    # Step 5: Map back to full N-length array (0 = not scored)
    ce_scores_full = np.zeros(N, dtype=np.float32)
    for cid, score in zip(top_ids, ce_norm):
        if cid in id_to_idx:
            ce_scores_full[id_to_idx[cid]] = float(score)

    np.save(ce_out, ce_scores_full)
    print(f"\nSaved ce_scores.npy: shape={ce_scores_full.shape}")
    print(f"  Scored: {(ce_scores_full > 0).sum():,}/{N:,} candidates")
    print(f"  Score range: {ce_norm.min():.4f} - {ce_norm.max():.4f}")
    print(f"  Median of scored: {ce_norm.median() if hasattr(ce_norm, 'median') else np.median(ce_norm):.4f}")

    # Quick sanity: who are the top 10?
    top10_idx = np.argsort(ce_scores_full)[::-1][:10]
    print(f"\nTop 10 by cross-encoder score:")
    for i, idx in enumerate(top10_idx, 1):
        cid = all_candidate_ids[idx]
        print(f"  {i:2}. {cid}  CE={ce_scores_full[idx]:.4f}")


if __name__ == '__main__':
    main()
