"""
compare_training_sets.py — Decide which training set to ship by measuring
cross-label robustness + keyword-stuffer resistance.

Compares models trained on:
  - consensus_balanced (current production)
  - consensus_hn (consensus + mined hard negatives)

Metrics:
  - Cross-label NDCG@10/@50 against rules AND consensus eval sets (robustness)
  - Stuffer-resistance: how many high-surface/low-fit candidates leak into top-100

Keeps whichever is more robust. This prevents box-ticking — we only ship hard
negatives if they measurably help.
"""

import json
import math
import pickle
import sys
import tempfile
import os
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

ARTS = Path('./artifacts')


def dcg(g, k):
    return sum((2**x - 1) / math.log2(i + 2) for i, x in enumerate(g[:k]))


def ndcg(ranked, labels, k):
    gains = [labels.get(c, 0) for c in ranked[:k]]
    ideal = sorted(labels.values(), reverse=True)
    idcg = dcg(ideal, k)
    return dcg(gains, k) / idcg if idcg > 0 else 0.0


def top100(scores, ids, hp):
    s = scores.copy()
    s[hp] = -np.inf
    r = np.round(s, 4)
    order = sorted(range(len(ids)), key=lambda i: (-r[i], ids[i]))
    return [ids[i] for i in order[:100]]


def train_score(X, labels, ids, beh, hp):
    from src.ltr import train_ltr, train_lgb, load_ltr_model, load_lgb_model, ensemble_predict
    td = tempfile.mkdtemp()
    xp, lp = os.path.join(td, 'x.json'), os.path.join(td, 'l.txt')
    train_ltr(X, labels, ids, save_path=xp, n_estimators=400, max_depth=5, learning_rate=0.04)
    train_lgb(X, labels, ids, save_path=lp, n_estimators=400, max_depth=5, learning_rate=0.04)
    sc = ensemble_predict(load_ltr_model(xp), load_lgb_model(lp), X)
    return sc * beh


def main():
    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        ids = pickle.load(f)
    X = np.load(ARTS / 'feature_matrix.npy')
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')

    # Eval label sets
    with open('./eval/labels_auto.json') as f:
        rules_eval = {k: int(v) for k, v in json.load(f).items()}
    with open('./eval/labels_consensus.json') as f:
        cons_eval = {k: int(v) for k, v in json.load(f).items()}

    # Surface score for stuffer-resistance check
    tfidf = np.load(ARTS / 'tfidf_scores.npy')
    surface_pct = np.argsort(np.argsort(tfidf)) / (len(ids) - 1)

    train_sets = {
        'consensus_balanced': './eval/labels_consensus_balanced.json',
        'consensus_hn': './eval/labels_consensus_hn.json',
    }

    print(f"{'Train set':<22} {'NDCG@10':>8} {'NDCG@50':>8} {'xlabel':>8} {'stuffers_top100':>16}")
    print("-" * 70)

    best_name, best_robust = None, -1
    for name, path in train_sets.items():
        with open(path) as f:
            labels = {k: int(v) for k, v in json.load(f).items()}
        scores = train_score(X, labels, ids, beh, hp)
        ranked = top100(scores, ids, hp)

        # Cross-label: avg NDCG@10 over both eval sets
        n10_rules = ndcg(ranked, rules_eval, 10)
        n10_cons = ndcg(ranked, cons_eval, 10)
        n50_cons = ndcg(ranked, cons_eval, 50)
        xlabel = (n10_rules + n10_cons) / 2

        # Stuffer resistance: how many top-100 are high-surface but low consensus tier
        stuffers = sum(1 for c in ranked
                       if surface_pct[ids.index(c)] >= 0.85 and cons_eval.get(c, 0) <= 1)

        print(f"{name:<22} {n10_cons:>8.4f} {n50_cons:>8.4f} {xlabel:>8.4f} {stuffers:>16}")

        if xlabel > best_robust:
            best_robust, best_name = xlabel, name

    print(f"\n>>> Most robust: {best_name} (cross-label NDCG@10 = {best_robust:.4f})")
    print(f">>> Ship training set: {best_name}")


if __name__ == '__main__':
    main()
