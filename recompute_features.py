"""
recompute_features.py — Re-extract features with the v2 enhanced schema.

Uses multiprocessing for ~8x speedup on multi-core machines.
Expected time: ~5-8 minutes on 8-core machine (vs 20+ min single-threaded).

Usage:
    python recompute_features.py
    python recompute_features.py --workers 8
    python recompute_features.py --skip-evidence
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from multiprocessing import Pool, cpu_count

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'


def _extract_one(line: str) -> tuple:
    """Extract features for a single JSONL line. Top-level for pickling."""
    from src.features import extract_features
    from src.honeypot import detect_honeypot
    from src.behavioral import compute_behavioral_multiplier
    from src.scorer import compute_evidence_score
    from src.company_quality import score_career_company_quality
    from src.trajectory import compute_trajectory_score

    cand = json.loads(line)
    cid = cand['candidate_id']

    try:
        feats = extract_features(cand)
        hp = detect_honeypot(cand)
        signals = cand.get('redrob_signals', {})
        beh = compute_behavioral_multiplier(signals)
        ev = compute_evidence_score(feats)
        co = score_career_company_quality(cand.get('career_history', []))
        tr = compute_trajectory_score(cand.get('career_history', []))
    except Exception:
        feats = {}
        hp = False
        beh = 0.75
        ev = 0.0
        co = 0.5
        tr = 0.5

    return cid, feats, hp, beh, ev, co, tr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=max(1, cpu_count() - 1),
                        help='Number of parallel workers')
    parser.add_argument('--skip-evidence', action='store_true')
    args = parser.parse_args()

    from src.ltr import build_feature_matrix, N_FEATURES

    print(f"Workers: {args.workers} (of {cpu_count()} CPUs)")
    print("Reading candidates...")

    lines = []
    with open(DATA_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)

    n_total = len(lines)
    print(f"  {n_total:,} candidates")
    print(f"\nExtracting features (v2 schema, {args.workers} workers)...")

    from tqdm import tqdm

    # Parallel extraction
    candidate_ids = []
    all_features = []
    evidence_scores = []
    behavioral_mults = []
    honeypot_flags = []
    company_scores = []
    trajectory_scores = []

    if args.workers > 1:
        chunksize = max(1, n_total // (args.workers * 20))
        with Pool(processes=args.workers) as pool:
            results = list(tqdm(
                pool.imap(_extract_one, lines, chunksize=chunksize),
                total=n_total, desc='Features'
            ))
    else:
        results = [_extract_one(line) for line in tqdm(lines, desc='Features')]

    # Unpack results (maintain original order from lines, not pool order)
    # imap preserves order, so results align with lines
    for cid, feats, hp, beh, ev, co, tr in results:
        candidate_ids.append(cid)
        all_features.append(feats)
        honeypot_flags.append(hp)
        behavioral_mults.append(beh)
        evidence_scores.append(ev)
        company_scores.append(co)
        trajectory_scores.append(tr)

    n = len(candidate_ids)
    print(f"\nExtracted {n:,} candidates")

    # Convert to arrays
    evidence_arr = np.array(evidence_scores, dtype=np.float32)
    behavioral_arr = np.array(behavioral_mults, dtype=np.float32)
    honeypot_arr = np.array(honeypot_flags, dtype=bool)
    company_arr = np.array(company_scores, dtype=np.float32)
    trajectory_arr = np.array(trajectory_scores, dtype=np.float32)

    print(f"  Evidence scores: mean={evidence_arr.mean():.3f}, "
          f"high(>0.3): {(evidence_arr > 0.3).sum():,}")
    print(f"  Honeypots: {honeypot_arr.sum()}")
    print(f"  Behavioral: mean={behavioral_arr.mean():.3f}")

    # Load TF-IDF scores if available (feature 36)
    tfidf_arr = None
    tfidf_path = ARTIFACTS / 'tfidf_scores.npy'
    if tfidf_path.exists():
        raw = np.load(tfidf_path)
        mn, mx = raw.min(), raw.max()
        if mx > mn:
            tfidf_arr = (raw - mn) / (mx - mn)
        else:
            tfidf_arr = np.full_like(raw, 0.5)
        tfidf_arr = tfidf_arr.astype(np.float32)
        print(f"  TF-IDF scores loaded")

    # Build feature matrix (35 or 36 features)
    print(f"\nBuilding feature matrix ({N_FEATURES} features)...")
    X = build_feature_matrix(all_features, behavioral_arr, company_arr, trajectory_arr, tfidf_arr)
    print(f"  Feature matrix: {X.shape}")

    # Save all artifacts
    print("\nSaving artifacts...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'wb') as f:
        pickle.dump(candidate_ids, f)
    with open(ARTIFACTS / 'features.pkl', 'wb') as f:
        pickle.dump(all_features, f)

    if not args.skip_evidence:
        np.save(ARTIFACTS / 'evidence_scores.npy', evidence_arr)

    np.save(ARTIFACTS / 'behavioral_mults.npy', behavioral_arr)
    np.save(ARTIFACTS / 'honeypot_flags.npy', honeypot_arr)
    np.save(ARTIFACTS / 'company_scores.npy', company_arr)
    np.save(ARTIFACTS / 'trajectory_scores.npy', trajectory_arr)
    np.save(ARTIFACTS / 'feature_matrix.npy', X)

    print("Done. Updated artifacts:")
    for f in sorted(ARTIFACTS.iterdir()):
        if f.is_file() and f.suffix in ('.npy', '.pkl', '.json', '.txt'):
            mb = f.stat().st_size / 1e6
            print(f"  {f.name:<35} {mb:6.1f} MB")


if __name__ == '__main__':
    main()
