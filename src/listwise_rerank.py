"""
listwise_rerank.py — Sliding-window listwise re-ranking (ConFit v3 technique).

Our LTR ensemble scores each candidate POINTWISE (independently). ConFit v3's key
insight: comparing candidates AGAINST EACH OTHER in a sliding window captures
relative quality the pointwise model misses.

Since we cannot call an LLM at rank time (banned), we implement the comparison
with a PAIRWISE model: a gradient-boosted classifier trained on feature
DIFFERENCES (cand_A - cand_B) to predict which of two candidates ranks higher.

At rank time (offline-trained model, fast inference):
  1. Start from the pointwise top-K (e.g. top 200)
  2. Slide a window of W=4 across the list, multiple passes (t=2, per ConFit v3)
  3. Within each window, reorder by the pairwise model's preference
  4. Diminishing returns after 2 passes (ConFit v3 finding)

This is tested against cross-label robustness; shipped only if it helps.
"""

import numpy as np
from pathlib import Path
from itertools import combinations


def build_pairwise_training(X, labels, candidate_ids, max_pairs=20000, seed=42):
    """Build (feature_diff, label) pairs from labeled candidates.
    label = 1 if A ranks above B (higher tier), 0 otherwise."""
    rng = np.random.default_rng(seed)
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled = [(id_to_idx[cid], int(t)) for cid, t in labels.items() if cid in id_to_idx]

    # Generate pairs with DIFFERENT tiers (clear preference)
    pairs = []
    ys = []
    by_tier = {}
    for idx, t in labeled:
        by_tier.setdefault(t, []).append(idx)

    tiers = sorted(by_tier.keys())
    # Sample cross-tier pairs
    attempts = 0
    while len(pairs) < max_pairs and attempts < max_pairs * 5:
        attempts += 1
        ta, tb = rng.choice(tiers, 2, replace=False)
        if ta == tb:
            continue
        ia = rng.choice(by_tier[ta])
        ib = rng.choice(by_tier[tb])
        # A is the higher-tier one
        if ta > tb:
            pairs.append((ia, ib)); ys.append(1)
        else:
            pairs.append((ia, ib)); ys.append(0)

    diffs = np.array([X[a] - X[b] for a, b in pairs], dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)
    return diffs, ys


def train_pairwise_model(X, labels, candidate_ids, save_path='./artifacts/pairwise_model.json'):
    """Train an XGBoost classifier on feature differences."""
    try:
        import xgboost as xgb
    except ImportError:
        return None

    diffs, ys = build_pairwise_training(X, labels, candidate_ids)
    print(f"  Pairwise training: {len(ys):,} candidate pairs")

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method='hist', n_jobs=-1, random_state=42,
        objective='binary:logistic', eval_metric='logloss',
    )
    model.fit(diffs, ys)
    model.save_model(save_path)
    return model


def load_pairwise_model(path='./artifacts/pairwise_model.json'):
    try:
        import xgboost as xgb
    except ImportError:
        return None
    if not Path(path).exists():
        return None
    m = xgb.XGBClassifier()
    m.load_model(path)
    return m


def sliding_window_rerank(top_indices, X, pairwise_model, window=4, passes=2):
    """
    Reorder top_indices using sliding-window pairwise comparisons.

    top_indices: list of candidate row-indices, in pointwise-score order (best first)
    Returns: reordered list of indices.
    """
    if pairwise_model is None:
        return top_indices

    order = list(top_indices)
    m = len(order)

    for p in range(passes):
        # Slide window across the list
        for start in range(0, m - window + 1):
            window_idx = order[start:start + window]
            # Score every pair within the window; compute a win-count per member
            wins = {i: 0 for i in window_idx}
            for a, b in combinations(window_idx, 2):
                diff = (X[a] - X[b]).reshape(1, -1).astype(np.float32)
                # P(a ranks above b)
                p_a = float(pairwise_model.predict_proba(diff)[0, 1])
                if p_a >= 0.5:
                    wins[a] += 1
                else:
                    wins[b] += 1
            # Reorder window by win-count (stable: ties keep original order)
            reordered = sorted(window_idx, key=lambda i: -wins[i])
            order[start:start + window] = reordered

    return order
