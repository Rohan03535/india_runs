"""
test_listwise.py — Does sliding-window listwise reranking improve the ranking?

Trains the pairwise model, applies sliding-window rerank to the pointwise top-200,
and compares NDCG before/after against both label sets. Ships only if it helps.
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


def main():
    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        ids = pickle.load(f)
    X = np.load(ARTS / 'feature_matrix.npy')
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')

    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
    xgb = load_ltr_model(str(ARTS / 'ltr_model.json'))
    lgb = load_lgb_model(str(ARTS / 'lgb_model.txt'))

    # Pointwise scores
    pointwise = ensemble_predict(xgb, lgb, X) * beh
    pointwise[hp] = -np.inf

    # Pointwise top-200 (we rerank within this)
    top200 = list(np.argsort(pointwise)[::-1][:200])

    with open('./eval/labels_consensus.json') as f:
        cons = {k: int(v) for k, v in json.load(f).items()}
    with open('./eval/labels_auto.json') as f:
        rules = {k: int(v) for k, v in json.load(f).items()}
    with open('./eval/labels_consensus_balanced.json') as f:
        train_labels = {k: int(v) for k, v in json.load(f).items()}

    # Train pairwise model
    from src.listwise_rerank import train_pairwise_model, sliding_window_rerank
    print("Training pairwise comparison model...")
    pw = train_pairwise_model(X, train_labels, ids,
                              save_path=str(ARTS / 'pairwise_model.json'))

    # Independent T5 set for leakage check
    all5_cons = set(c for c, t in cons.items() if t == 5)

    def evaluate(order_indices, tag):
        ranked = [ids[i] for i in order_indices[:100]]
        n50c = ndcg(ranked, cons, 50)
        n50r = ndcg(ranked, rules, 50)   # INDEPENDENT check (pairwise didn't train on full rules)
        n10c = ndcg(ranked, cons, 10)
        t5 = sum(1 for c in ranked if c in all5_cons) / max(len(all5_cons), 1)
        print(f"  {tag:<30} NDCG@50c={n50c:.4f}  NDCG@50r={n50r:.4f}  NDCG@10c={n10c:.4f}  T5rec={t5:.3f}")
        return n50c, n50r

    print("\nComparison (top-100 after reranking top-200):")
    print("  c = consensus labels (pairwise trained on subset), r = rules labels (independent)")
    base_c, base_r = evaluate(top200, "Pointwise (baseline)")

    for passes in [1, 2, 3, 4, 6]:
        reordered = sliding_window_rerank(top200, X, pw, window=4, passes=passes)
        c, r = evaluate(reordered, f"Listwise rerank (passes={passes})")

    print("\nDecision rule: ship listwise ONLY if it improves the INDEPENDENT")
    print("rules-label NDCG@50r (not just the consensus proxy it trained on).")


if __name__ == '__main__':
    main()
