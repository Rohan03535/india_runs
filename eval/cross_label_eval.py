"""
cross_label_eval.py — Cross-label robustness evaluation.

THE PROBLEM: We optimize against our own auto-labels. NDCG=1.0 on our labels
just means we fit our own rules — it says nothing about the TRUE human labels.

THE SOLUTION: Train on one label set, evaluate against MULTIPLE independent
label sets. A model that ranks well across ALL labeling views (rules, consensus,
domain-only, semantic) is robust to label choice — and therefore most likely to
match the true human ground truth.

This is the closest we can get to measuring true generalization without the
actual ground truth.

Label sets compared:
  - labels_auto.json:      rule-based tiers (v3 compute_tier)
  - labels_consensus.json: 6-LF weighted consensus
  - labels_soft.json:      continuous soft tiers (used as graded relevance)

Usage:
    python eval/cross_label_eval.py
"""

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

ARTS = Path('./artifacts')


def dcg(gains, k):
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked_ids, labels, k):
    gains = [labels.get(cid, 0) for cid in ranked_ids[:k]]
    ideal = sorted(labels.values(), reverse=True)
    idcg = dcg(ideal, k)
    return dcg(gains, k) / idcg if idcg > 0 else 0.0


def top100_ids(scores, cand_ids, honeypot_flags):
    scores = scores.copy()
    scores[honeypot_flags] = -np.inf
    rounded = np.round(scores, 4)
    sort_keys = [(-rounded[i], cand_ids[i]) for i in range(len(cand_ids))]
    ranked = sorted(range(len(cand_ids)), key=lambda i: sort_keys[i])
    return [cand_ids[i] for i in ranked[:100]]


def train_and_score(X, train_labels, cand_ids, behavioral, honeypot):
    """Train ensemble on train_labels, return scores for all candidates."""
    from src.ltr import train_ltr, train_lgb, load_ltr_model, load_lgb_model, ensemble_predict
    import tempfile, os

    tmpdir = tempfile.mkdtemp()
    xgb_path = os.path.join(tmpdir, 'xgb.json')
    lgb_path = os.path.join(tmpdir, 'lgb.txt')

    train_ltr(X, train_labels, cand_ids, save_path=xgb_path,
              n_estimators=400, max_depth=5, learning_rate=0.04)
    train_lgb(X, train_labels, cand_ids, save_path=lgb_path,
              n_estimators=400, max_depth=5, learning_rate=0.04)

    xgb_m = load_ltr_model(xgb_path)
    lgb_m = load_lgb_model(lgb_path)
    scores = ensemble_predict(xgb_m, lgb_m, X)
    return scores * behavioral


def main():
    print("Loading artifacts...")
    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        cand_ids = pickle.load(f)
    X = np.load(ARTS / 'feature_matrix.npy')
    behavioral = np.load(ARTS / 'behavioral_mults.npy')
    honeypot = np.load(ARTS / 'honeypot_flags.npy')
    print(f"  {len(cand_ids):,} candidates, {X.shape[1]} features")

    # Load all label sets
    label_sets = {}
    for name, path in [
        ('rules', './eval/labels_auto.json'),
        ('consensus', './eval/labels_consensus.json'),
    ]:
        p = Path(path)
        if p.exists():
            with open(p) as f:
                label_sets[name] = {k: int(v) for k, v in json.load(f).items()}

    # Soft labels (continuous) for graded relevance evaluation
    soft_labels = None
    if Path('./eval/labels_soft.json').exists():
        with open('./eval/labels_soft.json') as f:
            soft_labels = {k: float(v) for k, v in json.load(f).items()}

    # Training label sets (balanced versions)
    train_sets = {}
    for name, path in [
        ('rules', './eval/labels_balanced.json'),
        ('consensus', './eval/labels_consensus_balanced.json'),
    ]:
        p = Path(path)
        if p.exists():
            with open(p) as f:
                train_sets[name] = {k: int(v) for k, v in json.load(f).items()}

    print(f"\nTrain sets: {list(train_sets.keys())}")
    print(f"Eval sets: {list(label_sets.keys())}" +
          (" + soft" if soft_labels else ""))

    # Cross-evaluation matrix: train on X, eval on Y
    print("\n" + "=" * 80)
    print("CROSS-LABEL ROBUSTNESS MATRIX (NDCG@10)")
    print("Rows = trained on, Columns = evaluated against")
    print("=" * 80)

    results = {}
    all_scores = {}
    for train_name, train_labels in train_sets.items():
        print(f"\nTraining on '{train_name}' labels ({len(train_labels)} samples)...")
        scores = train_and_score(X, train_labels, cand_ids, behavioral, honeypot)
        all_scores[train_name] = scores
        ranked = top100_ids(scores, cand_ids, honeypot)

        results[train_name] = {}
        for eval_name, eval_labels in label_sets.items():
            ndcg = ndcg_at_k(ranked, eval_labels, 10)
            ndcg50 = ndcg_at_k(ranked, eval_labels, 50)
            results[train_name][eval_name] = (ndcg, ndcg50)

        # Soft label eval (graded)
        if soft_labels:
            soft_int = {k: int(round(v)) for k, v in soft_labels.items()}
            results[train_name]['soft'] = (
                ndcg_at_k(ranked, soft_int, 10),
                ndcg_at_k(ranked, soft_int, 50),
            )

    # Print matrix
    eval_names = list(label_sets.keys()) + (['soft'] if soft_labels else [])
    train_eval_label = 'Train \\ Eval'
    header = f"{train_eval_label:<14}" + "".join(f"{e:>16}" for e in eval_names)
    print("\n" + header)
    print("-" * len(header))
    for train_name in train_sets:
        row = f"{train_name:<14}"
        for eval_name in eval_names:
            n10, n50 = results[train_name].get(eval_name, (0, 0))
            row += f"  @10={n10:.3f}/@50={n50:.3f}"[:16].ljust(16)
        print(row)

    # Robustness score: average NDCG@10 across all eval sets (off-diagonal matters most)
    print("\n" + "=" * 80)
    print("ROBUSTNESS RANKING (avg NDCG@10 across ALL eval label sets)")
    print("Higher = more robust to label choice = more likely to match true labels")
    print("=" * 80)
    robustness = {}
    for train_name in train_sets:
        avg = np.mean([results[train_name][e][0] for e in eval_names])
        # Penalize self-evaluation (it's optimistic)
        cross_only = [results[train_name][e][0] for e in eval_names if e != train_name]
        cross_avg = np.mean(cross_only) if cross_only else avg
        robustness[train_name] = (avg, cross_avg)

    for train_name, (avg, cross) in sorted(robustness.items(), key=lambda x: -x[1][1]):
        print(f"  {train_name:<14} all-avg={avg:.4f}  cross-only={cross:.4f}")

    best = max(robustness.items(), key=lambda x: x[1][1])
    print(f"\n>>> MOST ROBUST: '{best[0]}' (cross-label NDCG@10 = {best[1][1]:.4f})")
    print(f">>> Recommendation: train final model on '{best[0]}' labels")

    # Agreement between the two models' top-100
    if len(all_scores) == 2:
        names = list(all_scores.keys())
        top_a = set(top100_ids(all_scores[names[0]], cand_ids, honeypot))
        top_b = set(top100_ids(all_scores[names[1]], cand_ids, honeypot))
        overlap = len(top_a & top_b)
        print(f"\nTop-100 overlap between '{names[0]}' and '{names[1]}' models: "
              f"{overlap}/100 ({overlap}%)")
        print("(high overlap = both labeling strategies agree on the best candidates)")


if __name__ == '__main__':
    main()
