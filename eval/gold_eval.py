"""
gold_eval.py — Measure the ranker against the INDEPENDENT gold set.

This is the honest referee. Unlike eval/ablation.py (which scores the model
against labels derived from the same features the model uses — circular), this
scores the model against eval/gold/labels_gold.json: tiers assigned by reading
raw profiles against the JD, blind to every feature and model score.

What it reports:
  1. Ranking quality over the gold-labeled candidates, using the EXACT
     competition composite (0.50·NDCG@10 + 0.30·NDCG@50 + 0.15·MAP + 0.05·P@10),
     plus Spearman/Kendall of model score vs gold tier.
  2. Recall: of gold tier-4/5 candidates, how many land in the model's GLOBAL
     top-100 (the slots we actually submit).
  3. Stratum diagnostics: does the model UNDER-rank plain-language strong
     candidates and OVER-rank keyword-stuffed traps? (the measured failure mode)
  4. Side-by-side: the same metrics against the circular consensus labels, to
     expose the gap between "looks good on our own labels" and "good on truth".

Usage:
    python eval/gold_eval.py
    python eval/gold_eval.py --scores artifacts/some_scores.npy   # eval any vector
"""

import argparse
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
ARTS = Path('./artifacts')
GOLD = Path('./eval/gold')


# ----------------------------- metrics ----------------------------- #
def dcg(gains, k):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg(ranked_tiers, all_tiers, k):
    idcg = dcg(sorted(all_tiers, reverse=True), k)
    return dcg(ranked_tiers, k) / idcg if idcg > 0 else 0.0


def map_score(ranked_tiers, thresh=3):
    n_rel, cum = 0, 0.0
    total = sum(1 for t in ranked_tiers if t >= thresh)
    if total == 0:
        return 0.0
    for i, t in enumerate(ranked_tiers, 1):
        if t >= thresh:
            n_rel += 1
            cum += n_rel / i
    return cum / total


def p_at_k(ranked_tiers, k, thresh=3):
    return sum(1 for t in ranked_tiers[:k] if t >= thresh) / k


def spearman(a, b):
    n = len(a)
    if n < 3:
        return float('nan')
    def rk(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = rk(a), rk(b)
    d = sum((ra[i] - rb[i]) ** 2 for i in range(n))
    return 1 - 6 * d / (n * (n * n - 1))


def composite(t10, t50, mp, p10):
    return 0.50 * t10 + 0.30 * t50 + 0.15 * mp + 0.05 * p10


def eval_ranking(cids_ranked, gold):
    """cids_ranked: gold cids best->worst by a score. gold: cid->tier."""
    tiers = [gold[c] for c in cids_ranked]
    all_t = list(gold.values())
    n10 = ndcg(tiers, all_t, 10)
    n50 = ndcg(tiers, all_t, 50)
    mp = map_score(tiers)
    p10 = p_at_k(tiers, 10)
    return n10, n50, mp, p10, composite(n10, n50, mp, p10)


# ----------------------------- gold set ----------------------------- #
def build_gold(honeypot_by_cid):
    """Merge independent gold labels + prior human labels; force honeypots->0."""
    gold = {}
    # independent 95
    gpath = GOLD / 'labels_gold.json'
    if gpath.exists():
        gold.update({k: int(v) for k, v in json.load(open(gpath)).items()})
    # submission-audit expansion batch (52 more, incl. our top-100 + gate-penalised)
    apath = GOLD / 'labels_gold_audit.json'
    if apath.exists():
        gold.update({k: int(v) for k, v in json.load(open(apath)).items()})
    # prior human-labeled 41 (don't overwrite the independent ones)
    sheet = Path('./human_eval/label_sheet.csv')
    if sheet.exists():
        import csv
        for row in csv.DictReader(open(sheet, encoding='utf-8')):
            t = row.get('your_tier', '').strip()
            if t != '' and row['candidate_id'] not in gold:
                gold[row['candidate_id']] = int(t)
    # spec: honeypots are forced to tier 0 in ground truth
    corrected = 0
    for cid in list(gold):
        if honeypot_by_cid.get(cid) and gold[cid] != 0:
            gold[cid] = 0
            corrected += 1
    return gold, corrected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', default=None, help='optional .npy score vector to eval instead of the LTR model')
    args = ap.parse_args()

    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        cand_ids = pickle.load(f)
    with open(ARTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)
    idx_of = {c: i for i, c in enumerate(cand_ids)}
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')

    # Production location-fit gate (mirrors rank.py): abroad candidates are
    # down-weighted for this India hybrid / no-visa-sponsorship role.
    loc_mults = np.ones(len(cand_ids), dtype=np.float32)
    for i, f in enumerate(all_features):
        if not f.get('in_india', False):
            loc_mults[i] = 0.80 if f.get('willing_to_relocate', False) else 0.50
    # Authenticity gate (claim-vs-evidence fake-experience penalty), if precomputed
    auth_mults = (np.load(ARTS / 'authenticity_mult.npy')
                  if (ARTS / 'authenticity_mult.npy').exists()
                  else np.ones(len(cand_ids), dtype=np.float32))
    honeypot_by_cid = {cand_ids[i]: bool(hp[i]) for i in range(len(cand_ids))}

    gold, corrected = build_gold(honeypot_by_cid)
    dist = Counter(gold.values())
    print(f"Gold set: {len(gold)} candidates "
          f"({corrected} honeypots force-corrected to 0)")
    print("  Tier dist:", {t: dist[t] for t in sorted(dist, reverse=True)})

    # ---- model score (LTR ensemble × behavioral, honeypots killed) ----
    if args.scores:
        scores = np.load(args.scores)
        label = f"scores={args.scores}"
    else:
        X = np.load(ARTS / 'feature_matrix.npy')
        from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
        xgb = load_ltr_model(str(ARTS / 'ltr_model.json'))
        lgb = load_lgb_model(str(ARTS / 'lgb_model.txt'))
        scores = ensemble_predict(xgb, lgb, X) * beh * loc_mults * auth_mults
        label = "LTR x behavioral x location x authenticity (full production gates)"
    scores = scores.copy()
    scores[hp] = -np.inf
    global_rank = {cand_ids[i]: r + 1 for r, i in enumerate(np.argsort(scores)[::-1])}

    # ---- ranking quality over the gold subset ----
    gold_cids = [c for c in gold if c in idx_of]
    ranked = sorted(gold_cids, key=lambda c: -scores[idx_of[c]])
    n10, n50, mp, p10, comp = eval_ranking(ranked, gold)
    # higher gold tier should pair with higher model score => positive Spearman
    safe = lambda v: -1e18 if v == -np.inf else float(v)
    sp = spearman([gold[c] for c in gold_cids],
                  [safe(scores[idx_of[c]]) for c in gold_cids])

    print(f"\n=== HONEST METRICS vs INDEPENDENT GOLD ({label}) ===")
    print(f"  NDCG@10={n10:.3f}  NDCG@50={n50:.3f}  MAP={mp:.3f}  P@10={p10:.3f}")
    print(f"  COMPOSITE (competition formula) = {comp:.3f}")
    print(f"  Spearman(model score, gold tier) = {sp:+.3f}")

    # ---- recall of strong candidates into the GLOBAL submitted top-100 ----
    strong = [c for c in gold_cids if gold[c] >= 4]
    in100 = sum(1 for c in strong if global_rank.get(c, 10**9) <= 100)
    print(f"\n  Gold tier-4/5 candidates: {len(strong)}; "
          f"in model GLOBAL top-100: {in100} ({100*in100//max(len(strong),1)}%)")

    # ---- stratum diagnostics (the measured failure mode) ----
    meta = json.load(open(GOLD / 'gold_meta.json')) if (GOLD / 'gold_meta.json').exists() else {}
    by_stratum = defaultdict(list)
    for c in gold_cids:
        st = meta.get(c, {}).get('stratum', 'prior_human')
        by_stratum[st].append(c)
    print("\n  Per-stratum: mean gold tier vs mean GLOBAL model rank")
    for st, cs in sorted(by_stratum.items()):
        mt = np.mean([gold[c] for c in cs])
        mr = np.median([global_rank.get(c, 10**9) for c in cs])
        print(f"    {st:<26} n={len(cs):<3} mean_tier={mt:.2f}  median_model_rank={int(mr)}")

    # ---- biggest disagreements (model vs gold) ----
    print("\n  Biggest model-vs-gold disagreements (gold tier vs model global rank):")
    def rank_to_tier(r):
        return 5 if r <= 10 else 4 if r <= 50 else 3 if r <= 100 else 2 if r <= 1000 else 1 if r <= 10000 else 0
    diffs = []
    for c in gold_cids:
        gt = gold[c]; mr = global_rank.get(c, 10**9); mte = rank_to_tier(mr)
        diffs.append((abs(gt - mte), c, gt, mr, mte))
    for gap, c, gt, mr, mte in sorted(diffs, reverse=True)[:10]:
        if gap >= 2:
            direction = "OVER-ranks" if mte > gt else "UNDER-ranks"
            print(f"    {c}  gold={gt}  model_rank=#{mr} (~tier {mte})  [{direction}]")

    # ---- contrast: same model vs the CIRCULAR consensus labels ----
    cpath = Path('./eval/labels_consensus.json')
    if cpath.exists():
        cons = {k: int(v) for k, v in json.load(open(cpath)).items()}
        ccids = [c for c in gold_cids if c in cons]   # same candidates, circular labels
        if len(ccids) >= 10:
            cranked = sorted(ccids, key=lambda c: -scores[idx_of[c]])
            cn10, cn50, cmp, cp10, ccomp = eval_ranking(
                cranked, {c: cons[c] for c in ccids})
            csp = spearman([cons[c] for c in ccids],
                           [safe(scores[idx_of[c]]) for c in ccids])
            agree = sum(1 for c in ccids if cons[c] == gold[c]) / len(ccids)
            print(f"\n=== CONTRAST: same candidates, CIRCULAR consensus labels ===")
            print(f"  COMPOSITE={ccomp:.3f}  Spearman={csp:+.3f}  "
                  f"(consensus-vs-gold label agreement: {agree*100:.0f}%)")
            print(f"  -> Gap between circular and honest composite: "
                  f"{ccomp - comp:+.3f}")


if __name__ == '__main__':
    main()
