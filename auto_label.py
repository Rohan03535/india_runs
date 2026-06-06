"""
auto_label.py — Automatically generate relevance tier labels for training LTR.

Since we know the exact rules the ground truth was built from (they're in the JD),
we can apply those rules systematically to create pseudo-labels.

This gives us ~500-1000 labeled examples to train LambdaMART on, which learns
the optimal feature weights (instead of our hand-tuned ones).

Tier definitions (matches competition ground truth):
  5 — Perfect fit: 5-9yr applied ML at product co, shipped ranking/search/recsys,
      eval framework evidence, pre-LLM ML, India/relocating, active, no disqualifiers
  4 — Strong: one soft gap (notice >30d, location needs relocation, YOE slightly off band)
  3 — Relevant: ML/IR/backend-ML at product co, missing one must-have [P@10 threshold]
  2 — Adjacent: good tech background but wrong domain (SWE at product co, or ML at services)
  1 — Weak: technical but no ML, or keyword-stuffer with wrong career
  0 — Disqualified: non-tech roles, consulting-only career, honeypots, CV/speech-only

This labels ALL candidates in the dataset deterministically.
We then sample a balanced subset for LTR training.
"""

import json
import pickle
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'
OUTPUT_LABELS = './eval/labels_auto.json'
OUTPUT_LABELS_BALANCED = './eval/labels_balanced.json'

# Behavioral thresholds for availability
ACTIVE_THRESHOLD_DAYS = 90        # active within 90 days = "active"
RESPONSE_RATE_THRESHOLD = 0.30    # response rate > 30% = "responsive"

from datetime import date
REFERENCE_DATE = date(2026, 6, 5)


def compute_tier(features: dict, signals: dict, honeypot: bool) -> int:
    """
    Assign relevance tier 0-5 based on the JD's explicit rules.
    This is the closest approximation to the human-built ground truth.
    """
    # Tier 0: Absolute disqualifiers
    if honeypot:
        return 0
    if features.get('is_fundamentally_nontech', False):
        return 0
    if features.get('services_only', False):
        return 0
    if features.get('cv_speech_primary', False):
        return 0

    # Count domain signals
    domain_hits = sum([
        features.get('has_retrieval', False),
        features.get('has_ranking', False),
        features.get('has_recsys', False),
        features.get('has_embeddings', False),
        features.get('has_vector_db', False),
    ])
    has_eval = features.get('has_eval_fw', False)
    has_prod = features.get('has_prod_deploy', False)
    pre_llm = features.get('pre_llm_ml_months', 0)
    prod_co_months = features.get('product_company_months', 0)
    yoe = features.get('yoe', 0)
    in_india = features.get('in_india', False)
    in_city = features.get('in_target_city', False)
    relocate = features.get('willing_to_relocate', False)
    title_chaser = features.get('is_title_chaser', False)
    has_tech_role = features.get('has_any_tech_role', False) or (
        features.get('n_ml_titles', 0) > 0)

    # Behavioral availability
    last_active_str = signals.get('last_active_date', '')
    try:
        last_active = date.fromisoformat(last_active_str)
        days_inactive = (REFERENCE_DATE - last_active).days
        is_active = days_inactive <= ACTIVE_THRESHOLD_DAYS
    except Exception:
        is_active = False

    is_responsive = signals.get('recruiter_response_rate', 0) >= RESPONSE_RATE_THRESHOLD
    open_to_work = signals.get('open_to_work_flag', False)
    notice_days = signals.get('notice_period_days', 60)

    # Location fit
    location_ok = in_city or (in_india and relocate) or in_india

    # Tier 5: Perfect match — all boxes checked
    if (
        domain_hits >= 3          # strong domain signals
        and has_eval               # evaluation framework
        and has_prod               # production deployment
        and pre_llm >= 12         # pre-LLM ML experience
        and prod_co_months >= 24  # product company tenure
        and 3 <= yoe <= 12        # experience range (generous)
        and location_ok           # location fit
        and is_active             # recently active
        and not title_chaser
    ):
        return 5

    # Tier 4: Strong — one soft gap
    # Has most signals but missing one requirement
    tier5_checks = [
        domain_hits >= 3,
        has_eval,
        has_prod,
        pre_llm >= 12,
        prod_co_months >= 24,
        3 <= yoe <= 12,
        location_ok,
        is_active,
        not title_chaser,
    ]
    n_passing = sum(tier5_checks)
    if n_passing >= 7:  # 7 out of 9 = one or two gaps
        return 4

    # Tier 3: Relevant — ML/IR/tech at product co, missing more requirements
    if (
        domain_hits >= 1          # at least some domain presence
        and prod_co_months >= 12  # some product company experience
        and has_tech_role         # at least one tech title
        and yoe >= 2              # not a fresh grad
    ):
        return 3

    # Tier 2: Adjacent — tech background but wrong domain or services company
    if has_tech_role and yoe >= 1:
        # SWE at product co, or ML at services, or adjacent tech
        return 2

    # Tier 1: Weak — some connection to tech but not ML
    if features.get('has_any_tech_role', False) or features.get('n_ml_titles', 0) > 0:
        return 1

    # Tier 0: Disqualified
    return 0


def main():
    print("Loading artifacts...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(ARTIFACTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)
    honeypot_flags = np.load(ARTIFACTS / 'honeypot_flags.npy')

    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    n = len(candidate_ids)
    print(f"  {n:,} candidates")

    # Generate labels for ALL candidates
    print("Generating labels...")
    all_labels = {}
    tier_counts = Counter()

    for cand in tqdm(open(DATA_FILE, encoding='utf-8'), total=n, desc='Labeling'):
        cand = json.loads(cand.strip())
        cid = cand['candidate_id']
        if cid not in id_to_idx:
            continue
        idx = id_to_idx[cid]
        feats = all_features[idx]
        signals = cand.get('redrob_signals', {})
        hp = bool(honeypot_flags[idx])

        tier = compute_tier(feats, signals, hp)
        all_labels[cid] = tier
        tier_counts[tier] += 1

    print(f"\nLabel distribution:")
    for tier in sorted(tier_counts.keys(), reverse=True):
        count = tier_counts[tier]
        bar = '#' * (count // 100)
        print(f"  Tier {tier}: {count:6,}  {bar}")

    # Save all labels
    Path(OUTPUT_LABELS).parent.mkdir(exist_ok=True)
    import json as json_mod
    with open(OUTPUT_LABELS, 'w') as f:
        json_mod.dump(all_labels, f)
    print(f"\nSaved {len(all_labels):,} labels to {OUTPUT_LABELS}")

    # Create balanced training set for LTR
    # Use all tier 4-5 (rare), all tier 3 (moderate), sample tier 0-2
    balanced = {}
    import random
    random.seed(42)

    by_tier = {t: [cid for cid, tier in all_labels.items() if tier == t]
               for t in range(6)}

    # Include all high tiers
    for tier in [5, 4, 3]:
        for cid in by_tier[tier]:
            balanced[cid] = tier

    # Sample lower tiers (we have thousands but only need a representative sample)
    for tier, n_sample in [(2, 500), (1, 300), (0, 200)]:
        candidates_this_tier = by_tier[tier]
        sampled = random.sample(candidates_this_tier,
                                min(n_sample, len(candidates_this_tier)))
        for cid in sampled:
            balanced[cid] = tier

    with open(OUTPUT_LABELS_BALANCED, 'w') as f:
        json_mod.dump(balanced, f)

    balanced_dist = Counter(balanced.values())
    print(f"\nBalanced training set: {len(balanced)} labels")
    for tier in sorted(balanced_dist.keys(), reverse=True):
        print(f"  Tier {tier}: {balanced_dist[tier]}")
    print(f"\nSaved to {OUTPUT_LABELS_BALANCED}")
    print("\nNext: python train_ltr.py --labels ./eval/labels_balanced.json")


if __name__ == '__main__':
    main()
