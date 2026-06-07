"""
compare_ensembles.py — Weighted-average vs RRF ensemble fusion.

Tests both fusion methods (with the full 3-model ensemble incl. neural ranker)
against cross-label robustness. Ships whichever is more robust — no box-ticking.
"""

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
ARTS = Path('./artifacts')


def dcg(g, k):
    return sum((2**x - 1) / math.log2(i + 2) for i, x in enumerate(g[:k]))


def ndcg(ranked, labels, k):
    gains = [labels.get(c, 0) for c in ranked[:k]]
    idcg = dcg(sorted(labels.values(), reverse=True), k)
    return dcg(gains, k) / idcg if idcg > 0 else 0.0


def top100(scores, ids, hp):
    s = scores.copy(); s[hp] = -np.inf
    r = np.round(s, 4)
    order = sorted(range(len(ids)), key=lambda i: (-r[i], ids[i]))
    return [ids[i] for i in order[:100]]


def main():
    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        ids = pickle.load(f)
    X = np.load(ARTS / 'feature_matrix.npy')
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')

    from src.ltr import (load_ltr_model, load_lgb_model, ensemble_predict,
                         ensemble_predict_rrf)
    from src.neural_ranker import load_neural_ranker

    xgb = load_ltr_model(str(ARTS / 'ltr_model.json'))
    lgb = load_lgb_model(str(ARTS / 'lgb_model.txt'))
    neural = load_neural_ranker(str(ARTS / 'neural_ranker.pkl'))

    with open('./eval/labels_auto.json') as f:
        rules_eval = {k: int(v) for k, v in json.load(f).items()}
    with open('./eval/labels_consensus.json') as f:
        cons_eval = {k: int(v) for k, v in json.load(f).items()}

    methods = {
        'weighted_avg (3-model)': ensemble_predict(xgb, lgb, X, neural_model=neural),
        'RRF (3-model)':          ensemble_predict_rrf(xgb, lgb, X, neural_model=neural),
        'weighted_avg (XGB+LGB)': ensemble_predict(xgb, lgb, X),
        'RRF (XGB+LGB)':          ensemble_predict_rrf(xgb, lgb, X, neural_model=None),
    }

    print(f"{'Method':<26} {'NDCG@10c':>9} {'NDCG@50c':>9} {'NDCG@10r':>9} {'xlabel':>8} {'T5rec':>7}")
    print("-" * 76)

    best_name, best = None, -1
    all_5 = [c for c, t in cons_eval.items() if t == 5]
    for name, scores in methods.items():
        ranked = top100(scores * beh, ids, hp)
        n10c = ndcg(ranked, cons_eval, 10)
        n50c = ndcg(ranked, cons_eval, 50)
        n10r = ndcg(ranked, rules_eval, 10)
        xlabel = (n10c + n10r) / 2
        t5 = sum(1 for c in ranked if c in set(all_5)) / max(len(all_5), 1)
        print(f"{name:<26} {n10c:>9.4f} {n50c:>9.4f} {n10r:>9.4f} {xlabel:>8.4f} {t5:>7.3f}")
        if xlabel > best:
            best, best_name = xlabel, name

    print(f"\n>>> Most robust fusion: {best_name} (cross-label = {best:.4f})")


if __name__ == '__main__':
    main()
