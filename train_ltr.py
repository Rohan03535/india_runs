"""
train_ltr.py — Train the LambdaMART Learning-to-Rank model.

Run this AFTER:
  1. precompute.py (to get feature_matrix.npy)
  2. Labeling at least 100 candidates via eval/local_eval.py --mode label

Usage:
    # First label some candidates
    python eval/local_eval.py --mode label --n-sample 300

    # Then train
    python train_ltr.py --labels ./eval/labels.json

    # Evaluate
    python eval/local_eval.py --mode score --submission ./submission.csv --labels ./eval/labels.json
    python eval/local_eval.py --mode ablation --labels ./eval/labels.json
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', default='./eval/labels.json',
                        help='Labels JSON: {candidate_id: tier}')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--n-estimators', type=int, default=400)
    parser.add_argument('--max-depth', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--cv', action='store_true',
                        help='Run leave-one-out cross-validation before training')
    args = parser.parse_args()

    arts = Path(args.artifacts)
    labels_path = Path(args.labels)

    if not labels_path.exists():
        print(f"Labels file not found: {labels_path}")
        print("Run: python eval/local_eval.py --mode label --n-sample 300")
        return

    # Load labels
    with open(labels_path) as f:
        labels = {k: int(v) for k, v in json.load(f).items()}
    print(f"Loaded {len(labels)} labeled candidates")

    # Tier distribution
    from collections import Counter
    dist = Counter(labels.values())
    print("Label distribution:", dict(sorted(dist.items())))

    # Load feature matrix and candidate IDs
    X = np.load(arts / 'feature_matrix.npy')
    with open(arts / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)

    # ------------------------------------------------------------------ #
    # Optional: cross-validation to check overfitting                     #
    # ------------------------------------------------------------------ #
    if args.cv:
        _run_cv(X, labels, candidate_ids)

    # ------------------------------------------------------------------ #
    # Train final model on all labels                                     #
    # ------------------------------------------------------------------ #
    from src.ltr import train_ltr
    model = train_ltr(
        X, labels, candidate_ids,
        save_path=str(arts / 'ltr_model.json'),
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
    )

    # ------------------------------------------------------------------ #
    # Feature importance (XGBoost built-in — no SHAP needed)            #
    # ------------------------------------------------------------------ #
    print("\nFeature importance (gain-based):")
    from src.ltr import FEATURE_NAMES
    scores = model.get_booster().get_score(importance_type='gain')
    # Map feature indices to names
    importance_by_name = {}
    for feat_key, score in scores.items():
        # XGBoost uses 'f0', 'f1', ... as feature names when no names set
        idx = int(feat_key.replace('f', ''))
        if idx < len(FEATURE_NAMES):
            importance_by_name[FEATURE_NAMES[idx]] = score
    sorted_importance = sorted(importance_by_name.items(), key=lambda x: -x[1])
    total = sum(importance_by_name.values()) or 1
    for name, score in sorted_importance[:15]:
        bar = '#' * int(score / total * 100)
        print(f"  {name:<30} {score/total*100:5.1f}%  {bar}")

    # ------------------------------------------------------------------ #
    # Quick sanity check: score all labeled candidates                    #
    # ------------------------------------------------------------------ #
    print("\nSanity check — top 10 predicted vs actual tier:")
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled_data = [(cid, tier, id_to_idx.get(cid)) for cid, tier in labels.items()
                    if cid in id_to_idx]
    ltr_preds = model.predict(X)
    labeled_data.sort(key=lambda x: -ltr_preds[x[2]] if x[2] is not None else 0)
    print(f"{'Rank':>5}  {'Tier':>5}  {'LTR pred':>10}  CandID")
    for i, (cid, tier, idx) in enumerate(labeled_data[:20], 1):
        pred = ltr_preds[idx]
        flag = " *** " if tier >= 4 else ""
        print(f"{i:>5}  {tier:>5}  {pred:>10.4f}  {cid}{flag}")


def _run_cv(X, labels, candidate_ids):
    """Leave-one-out cross-validation to detect overfitting."""
    try:
        import xgboost as xgb
    except ImportError:
        print("XGBoost not installed")
        return

    from src.ltr import FEATURE_NAMES
    import math

    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled = [(cid, tier, id_to_idx[cid]) for cid, tier in labels.items()
               if cid in id_to_idx]

    n_labeled = len(labeled)
    print(f"\nRunning {n_labeled}-fold CV (leave-one-out)...")

    from eval.local_eval import ndcg_at_k

    # Compute full predictions for each fold
    ndcg_scores = []
    for leave_out in range(0, n_labeled, max(1, n_labeled // 10)):
        # Train on 90%, evaluate on 10%
        train_set = [labeled[j] for j in range(n_labeled) if j != leave_out]
        test_set = [labeled[j] for j in range(n_labeled) if j == leave_out]

        X_train = X[[s[2] for s in train_set]]
        y_train = np.array([s[1] for s in train_set], dtype=np.float32)

        model = xgb.XGBRanker(
            objective='rank:ndcg', n_estimators=200, max_depth=4,
            learning_rate=0.05, n_jobs=-1, random_state=42,
        )
        model.fit(X_train, y_train, qid=np.zeros(len(y_train), dtype=int))

        # Score all 100K
        all_preds = model.predict(X)

        # Build ranked list vs test ground truth
        test_labels = {s[0]: s[1] for s in test_set}
        ranked_ids = [candidate_ids[i] for i in np.argsort(all_preds)[::-1][:100]]
        ndcg = ndcg_at_k(ranked_ids, test_labels, 10)
        ndcg_scores.append(ndcg)

    print(f"CV NDCG@10: {np.mean(ndcg_scores):.4f} ± {np.std(ndcg_scores):.4f}")


if __name__ == '__main__':
    main()
