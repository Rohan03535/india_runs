"""
train_ltr.py — Train XGBoost LambdaMART + LightGBM LambdaMART ensemble.

v2: Trains both XGBoost and LightGBM, saves both models for ensemble at
    ranking time. Ensemble typically improves NDCG by 1-3%.

Usage:
    python train_ltr.py --labels ./eval/labels_balanced.json
    python train_ltr.py --labels ./eval/labels_balanced.json --cv
    python train_ltr.py --labels ./eval/labels_balanced.json --xgb-only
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
    parser.add_argument('--labels', default='./eval/labels_balanced.json')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--n-estimators', type=int, default=500)
    parser.add_argument('--max-depth', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.04)
    parser.add_argument('--cv', action='store_true', help='Run cross-validation')
    parser.add_argument('--xgb-only', action='store_true', help='Skip LightGBM')
    parser.add_argument('--all-labels', action='store_true',
                        help='Train on ALL 100K auto-labels (not just balanced subset)')
    args = parser.parse_args()

    arts = Path(args.artifacts)
    labels_path = Path(args.labels)

    if not labels_path.exists():
        print(f"Labels file not found: {labels_path}")
        print("Run: python auto_label.py")
        return

    with open(labels_path) as f:
        labels = {k: int(v) for k, v in json.load(f).items()}
    print(f"Loaded {len(labels):,} labeled candidates")

    # --all-labels mode: if balanced labels requested but all_labels flag set,
    # override with all 100K labels
    if args.all_labels:
        all_labels_path = Path('./eval/labels_auto.json')
        if all_labels_path.exists():
            with open(all_labels_path) as f:
                labels = {k: int(v) for k, v in json.load(f).items()}
            print(f"ALL-LABELS mode: using {len(labels):,} auto-labels (100K training set)")

    from collections import Counter
    dist = Counter(labels.values())
    print("Label distribution:", dict(sorted(dist.items())))

    X = np.load(arts / 'feature_matrix.npy')
    with open(arts / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)

    print(f"Feature matrix: {X.shape}")

    # ---- Optional: cross-validation ----
    if args.cv:
        _run_cv(X, labels, candidate_ids)

    # ---- Train XGBoost LambdaMART ----
    from src.ltr import train_ltr, FEATURE_NAMES
    xgb_model = train_ltr(
        X, labels, candidate_ids,
        save_path=str(arts / 'ltr_model.json'),
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
    )

    # ---- Train LightGBM LambdaMART ----
    if not args.xgb_only:
        from src.ltr import train_lgb
        lgb_model = train_lgb(  # type: ignore
            X, labels, candidate_ids,
            save_path=str(arts / 'lgb_model.txt'),
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.lr,
        )
    else:
        lgb_model = None

    # ---- Train Neural Ranker (kept as tested artifact; not in default blend) ----
    if not args.xgb_only:
        print("\nTraining neural ranker (diagnostic artifact)...")
        try:
            from src.neural_ranker import train_neural_ranker
            train_neural_ranker(
                X, labels, candidate_ids,
                save_path=str(arts / 'neural_ranker.pkl'),
                n_epochs=60,
            )
        except Exception as e:
            print(f"  Neural ranker failed: {e}")

    # ---- Train pairwise model for listwise sliding-window rerank ----
    print("\nTraining pairwise comparison model (for listwise rerank)...")
    try:
        from src.listwise_rerank import train_pairwise_model
        train_pairwise_model(X, labels, candidate_ids,
                             save_path=str(arts / 'pairwise_model.json'))
        print("  Pairwise model saved.")
    except Exception as e:
        print(f"  Pairwise model failed: {e}")

    # ---- Feature importance ----
    print("\nXGBoost Feature importance (gain-based):")
    scores = xgb_model.get_booster().get_score(importance_type='gain')
    importance_by_name = {}
    for feat_key, score in scores.items():
        idx = int(feat_key.replace('f', ''))
        if idx < len(FEATURE_NAMES):
            importance_by_name[FEATURE_NAMES[idx]] = score
    sorted_imp = sorted(importance_by_name.items(), key=lambda x: -x[1])
    total = sum(importance_by_name.values()) or 1
    for name, score in sorted_imp[:20]:
        bar = '#' * int(score / total * 80)
        print(f"  {name:<35} {score/total*100:5.1f}%  {bar}")

    # ---- Sanity check: score labeled candidates ----
    print("\nSanity check — top 20 labeled candidates by ensemble score:")
    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
    xgb_m = load_ltr_model(str(arts / 'ltr_model.json'))
    lgb_m = load_lgb_model(str(arts / 'lgb_model.txt')) if not args.xgb_only else None

    all_preds = ensemble_predict(xgb_m, lgb_m, X)

    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled_data = [(cid, tier, id_to_idx.get(cid))
                    for cid, tier in labels.items() if cid in id_to_idx]
    labeled_data.sort(key=lambda x: -all_preds[x[2]] if x[2] is not None else 0)

    print(f"  {'Rank':>5}  {'Tier':>5}  {'Score':>8}  CandID")
    for i, (cid, tier, idx) in enumerate(labeled_data[:20], 1):
        pred = all_preds[idx]
        flag = " *** TIER5" if tier == 5 else (" ** TIER4" if tier == 4 else "")
        print(f"  {i:>5}  {tier:>5}  {pred:>8.4f}  {cid}{flag}")

    # ---- NDCG sanity on labeled set ----
    import math
    all_ids_ranked = sorted(candidate_ids, key=lambda cid: -all_preds[id_to_idx[cid]]
                            if cid in id_to_idx else 0)
    gains = [labels.get(cid, 0) for cid in all_ids_ranked[:50]]
    ideal = sorted(labels.values(), reverse=True)

    def dcg(gains, k):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))

    ndcg10 = dcg(gains, 10) / dcg(ideal, 10) if dcg(ideal, 10) > 0 else 0
    ndcg50 = dcg(gains, 50) / dcg(ideal, 50) if dcg(ideal, 50) > 0 else 0
    print(f"\nSanity NDCG@10={ndcg10:.4f}  NDCG@50={ndcg50:.4f}")
    print("(computed against auto-labels — relative comparison only)")
    print("\nNext: python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv")


def _run_cv(X, labels, candidate_ids):
    """K-fold cross-validation to detect overfitting."""
    try:
        import xgboost as xgb
    except ImportError:
        print("XGBoost not available for CV")
        return

    from src.ltr import FEATURE_NAMES
    import math

    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled = [(cid, tier, id_to_idx[cid]) for cid, tier in labels.items()
               if cid in id_to_idx]

    n_labeled = len(labeled)
    n_folds = 5
    fold_size = n_labeled // n_folds
    print(f"\nRunning {n_folds}-fold cross-validation ({n_labeled} labeled samples)...")

    ndcg_scores = []
    for fold in range(n_folds):
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < n_folds - 1 else n_labeled

        train_set = labeled[:val_start] + labeled[val_end:]
        val_set = labeled[val_start:val_end]

        X_tr = X[[s[2] for s in train_set]]
        y_tr = np.array([s[1] for s in train_set], dtype=np.float32)

        m = xgb.XGBRanker(
            objective='rank:ndcg', n_estimators=300, max_depth=5,
            learning_rate=0.05, n_jobs=-1, random_state=42,
        )
        m.fit(X_tr, y_tr, group=[len(y_tr)])

        all_preds = m.predict(X)
        val_labels = {s[0]: s[1] for s in val_set}
        ranked_ids = [candidate_ids[i] for i in np.argsort(all_preds)[::-1][:100]]

        gains = [val_labels.get(cid, 0) for cid in ranked_ids[:10]]
        ideal = sorted(val_labels.values(), reverse=True)

        def dcg(g, k):
            return sum((2**gv - 1) / math.log2(i + 2) for i, gv in enumerate(g[:k]))

        idcg = dcg(ideal, 10)
        ndcg = dcg(gains, 10) / idcg if idcg > 0 else 0
        ndcg_scores.append(ndcg)
        print(f"  Fold {fold+1}: NDCG@10={ndcg:.4f}")

    print(f"CV NDCG@10: {np.mean(ndcg_scores):.4f} ± {np.std(ndcg_scores):.4f}")


if __name__ == '__main__':
    main()
