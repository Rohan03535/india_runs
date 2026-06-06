"""
compute_extras.py — Add company quality, trajectory, BM25, and feature matrix
to existing artifacts WITHOUT re-running the full feature extraction.

Assumes candidate_ids.pkl, features.pkl, evidence_scores.npy,
behavioral_mults.npy already exist.

Run AFTER embed_fast.py is done (to avoid memory competition).
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'


def load_candidates_stream():
    """Stream candidates from JSONL without loading all into RAM."""
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    print("Loading existing artifacts...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(ARTIFACTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)
    behavioral_mults = np.load(ARTIFACTS / 'behavioral_mults.npy')

    n = len(candidate_ids)
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    print(f"  {n:,} candidates loaded")

    # ------------------------------------------------------------------ #
    # 1. Company quality + trajectory scores                               #
    # ------------------------------------------------------------------ #
    co_path = ARTIFACTS / 'company_scores.npy'
    tr_path = ARTIFACTS / 'trajectory_scores.npy'

    if co_path.exists() and tr_path.exists():
        print("company_scores.npy and trajectory_scores.npy already exist — skipping")
        company_scores = np.load(co_path)
        trajectory_scores = np.load(tr_path)
    else:
        print("Computing company quality and trajectory scores...")
        from src.company_quality import score_career_company_quality
        from src.trajectory import compute_trajectory_score

        company_scores = np.full(n, 0.5, dtype=np.float32)
        trajectory_scores = np.full(n, 0.5, dtype=np.float32)

        for cand in tqdm(load_candidates_stream(), total=n, desc='Company+Trajectory'):
            cid = cand['candidate_id']
            if cid not in id_to_idx:
                continue
            idx = id_to_idx[cid]
            try:
                company_scores[idx] = score_career_company_quality(cand.get('career_history', []))
                trajectory_scores[idx] = compute_trajectory_score(cand.get('career_history', []))
            except Exception:
                pass  # Keep defaults on error

        np.save(co_path, company_scores)
        np.save(tr_path, trajectory_scores)
        print(f"Saved company_scores.npy (mean={company_scores.mean():.3f})")
        print(f"Saved trajectory_scores.npy (mean={trajectory_scores.mean():.3f})")

    # ------------------------------------------------------------------ #
    # 2. Feature matrix for LTR                                           #
    # ------------------------------------------------------------------ #
    fm_path = ARTIFACTS / 'feature_matrix.npy'
    if fm_path.exists():
        print("feature_matrix.npy already exists — skipping")
    else:
        print("Building LTR feature matrix...")
        from src.ltr import build_feature_matrix
        X = build_feature_matrix(all_features, behavioral_mults,
                                  company_scores, trajectory_scores)
        np.save(fm_path, X)
        print(f"Saved feature_matrix.npy: shape={X.shape}")

    # ------------------------------------------------------------------ #
    # 3. BM25 index                                                       #
    # ------------------------------------------------------------------ #
    bm25_path = ARTIFACTS / 'bm25_index.pkl'
    if bm25_path.exists():
        print("bm25_index.pkl already exists — skipping")
    else:
        print("Building BM25 index (this takes ~2 min)...")
        from src.bm25_recall import build_bm25_index

        print("  Loading career prose...")
        prose_ordered = [''] * n
        for cand in tqdm(load_candidates_stream(), total=n, desc='Loading prose'):
            cid = cand['candidate_id']
            if cid not in id_to_idx:
                continue
            idx = id_to_idx[cid]
            profile = cand['profile']
            parts = []
            if profile.get('headline'):
                parts.append(profile['headline'])
            if profile.get('summary'):
                parts.append(profile['summary'])
            for role in cand.get('career_history', []):
                desc = role.get('description', '')
                if desc:
                    parts.append(desc)
            prose_ordered[idx] = ' '.join(parts)

        build_bm25_index(prose_ordered, str(bm25_path))

    # ------------------------------------------------------------------ #
    # 4. Summary                                                          #
    # ------------------------------------------------------------------ #
    print("\nArtifacts now available:")
    for f in sorted(ARTIFACTS.iterdir()):
        if f.is_file():
            mb = f.stat().st_size / 1e6
            print(f"  {f.name:<35} {mb:6.1f} MB")
        elif f.is_dir():
            total = sum(g.stat().st_size for g in f.rglob('*') if g.is_file())
            print(f"  {f.name}/ {total/1e6:6.1f} MB")


if __name__ == '__main__':
    main()
