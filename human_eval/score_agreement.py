"""
score_agreement.py — Compare YOUR blind human labels to the model's ranking.

Run AFTER you've filled human_eval/label_sheet.csv with tiers 0-5.

Computes:
  - Spearman & Kendall rank correlation (human tier vs model rank)
  - Top-10 overlap (do the model's top picks match your tier 4-5?)
  - Attention checks: did you (and the model) reject the planted honeypots/stuffers?
  - The specific disagreements, so you can see WHERE model and human diverge.

Interpretation:
  - Spearman > 0.7  : model tracks human judgment well -> submit with confidence
  - Spearman 0.4-0.7: partial agreement -> inspect the disagreements below
  - Spearman < 0.4  : model and human disagree badly -> the model is fitting its
                      own proxy, not real fit. THIS is what you need to know.
"""

import json
import csv
from pathlib import Path

HERE = Path(__file__).parent


def spearman(human, model_rank):
    """Spearman correlation between human tier (higher=better) and model rank
    (lower=better, so we negate). Manual implementation, no scipy dependency."""
    n = len(human)
    if n < 3:
        return None
    # Convert to ranks
    def rankdata(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks
    # human: higher tier = better. model: lower rank = better -> use -rank
    hr = rankdata(human)
    mr = rankdata([-m for m in model_rank])
    dsum = sum((hr[i] - mr[i]) ** 2 for i in range(n))
    return 1 - (6 * dsum) / (n * (n * n - 1))


def kendall(human, model_rank):
    n = len(human)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            # human ordering vs model ordering
            h = human[i] - human[j]
            m = -(model_rank[i] - model_rank[j])  # lower rank better
            if h * m > 0:
                conc += 1
            elif h * m < 0:
                disc += 1
    total = conc + disc
    return (conc - disc) / total if total else None


def main():
    # Load human labels
    labels = {}
    with open(HERE / 'label_sheet.csv', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            t = row['your_tier'].strip()
            if t != '':
                labels[row['candidate_id']] = int(t)

    if len(labels) < 5:
        print(f"Only {len(labels)} labels filled in. Fill in human_eval/label_sheet.csv first.")
        print("(open human_eval/profiles_to_label.md, assign each a tier 0-5)")
        return

    with open(HERE / 'model_opinion.json') as f:
        model_op = json.load(f)

    cids = [c for c in labels if c in model_op]
    human = [labels[c] for c in cids]
    model_rank = [model_op[c]['model_rank'] for c in cids]

    print(f"Comparing {len(cids)} hand-labeled candidates vs model ranking.\n")

    sp = spearman(human, model_rank)
    kt = kendall(human, model_rank)
    print(f"Spearman correlation (human tier vs model rank): {sp:+.3f}")
    print(f"Kendall tau:                                     {kt:+.3f}")
    if sp is not None:
        if sp > 0.7:
            print("  -> STRONG agreement. The model tracks your judgment. Submit with confidence.")
        elif sp > 0.4:
            print("  -> PARTIAL agreement. Inspect the disagreements below.")
        else:
            print("  -> WEAK agreement. The model may be fitting its proxy, not real fit. Investigate.")

    # Top-overlap: of candidates you rated 4-5, how many did the model put in top-100?
    human_strong = [c for c in cids if labels[c] >= 4]
    if human_strong:
        model_caught = sum(1 for c in human_strong if model_op[c]['in_top100'])
        print(f"\nOf {len(human_strong)} candidates YOU rated tier 4-5, "
              f"model put {model_caught} in its top-100 "
              f"({100*model_caught//max(len(human_strong),1)}%).")

    # Attention checks: planted honeypots — did you reject them?
    honeypots = [c for c in cids if model_op[c]['is_honeypot']]
    if honeypots:
        print(f"\nAttention check (planted honeypots you labeled):")
        for c in honeypots:
            ok = "correctly rejected" if labels[c] <= 1 else "*** you rated this HIGH ***"
            print(f"  {c}: your tier={labels[c]}  ({ok})")

    # Biggest disagreements (model high, human low — or vice versa)
    print(f"\nBiggest model-vs-human disagreements:")
    disagreements = []
    for c in cids:
        # Normalize: model rank -> pseudo-tier (top -> 5, far -> 0)
        mr = model_op[c]['model_rank']
        model_tier_est = 5 if mr <= 10 else 4 if mr <= 50 else 3 if mr <= 100 else \
                         2 if mr <= 1000 else 1 if mr <= 10000 else 0
        gap = abs(labels[c] - model_tier_est)
        disagreements.append((gap, c, labels[c], mr, model_tier_est))
    disagreements.sort(reverse=True)
    for gap, c, ht, mr, mte in disagreements[:8]:
        if gap >= 2:
            direction = "model OVER-ranks" if mte > ht else "model UNDER-ranks"
            print(f"  {c}: you={ht}, model_rank=#{mr} (~tier {mte})  [{direction}, gap {gap}]")
    if all(d[0] < 2 for d in disagreements):
        print("  (no major disagreements — model and human broadly agree)")

    # Special: CAND_0000031
    if 'CAND_0000031' in labels:
        c = 'CAND_0000031'
        print(f"\nThe plain-language Tier-5 test (CAND_0000031, Swiggy RecSys):")
        print(f"  Your tier: {labels[c]}  |  Model rank: #{model_op[c]['model_rank']}")
        if labels[c] >= 4 and model_op[c]['model_rank'] > 30:
            print(f"  -> You rate it strong but model buried it at #{model_op[c]['model_rank']}. "
                  f"Evidence the model under-weights plain-language fits.")


if __name__ == '__main__':
    main()
