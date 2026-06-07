"""
auto_label.py — Auto-generate relevance tier labels for LTR training.

v2: Uses depth features and continuous signals for more nuanced tier assignment.
    Depth = how many patterns matched (e.g., ranking_depth=5 is stronger signal
    than ranking_depth=1). Tier-5 now requires depth evidence, not just boolean.

Tier definitions:
  5 — Perfect: deep domain signals (depth>=2 for ranking+eval), pre-LLM ML,
      product co, India, active, no disqualifiers
  4 — Strong: strong signals but one gap (location, notice period, YOE slightly off)
  3 — Relevant: has ranking/retrieval/recsys, product co, tech role
  2 — Adjacent: tech background but wrong domain or services company
  1 — Weak: tech role but shallow/no ML
  0 — Disqualified: non-tech, services-only, CV/speech-primary, honeypot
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

ACTIVE_THRESHOLD_DAYS = 90
RESPONSE_RATE_THRESHOLD = 0.30

from datetime import date
REFERENCE_DATE = date(2026, 6, 5)


def compute_tier(features: dict, signals: dict, honeypot: bool) -> int:
    """
    Assign relevance tier 0-5 using v2 depth-aware logic.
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
    # v4: Pure research without production = explicit JD disqualifier
    if features.get('research_only', False):
        return 0

    # Domain signals (boolean + depth)
    domain_hits = features.get('domain_count', 0)
    ranking_depth = features.get('ranking_depth', 0)
    eval_depth = features.get('eval_depth', 0)
    retrieval_depth = features.get('retrieval_depth', 0)
    embedding_depth = features.get('embedding_depth', 0)
    recsys_depth = features.get('recsys_depth', 0)

    # Deep domain signal: multiple pattern matches = strong evidence
    deep_ranking = ranking_depth >= 2
    deep_eval = eval_depth >= 2
    deep_retrieval = retrieval_depth >= 2

    has_eval = features.get('has_eval_fw', False)
    has_prod = features.get('has_prod_deploy', False)
    pre_llm = features.get('pre_llm_ml_months', 0)
    pre_llm_domain = features.get('pre_llm_domain_months', 0)  # v3
    prod_co_months = features.get('product_company_months', 0)
    yoe = features.get('yoe', 0)
    in_india = features.get('in_india', False)
    in_city = features.get('in_target_city', False)
    relocate = features.get('willing_to_relocate', False)
    title_chaser = features.get('is_title_chaser', False)
    has_tech_role = features.get('has_any_tech_role', False) or (
        features.get('n_ml_titles', 0) > 0)
    services_ratio = features.get('services_ratio', 0.0)
    jd_keywords = features.get('jd_keyword_count', 0)
    edu_quality = features.get('edu_quality', 0.3)
    is_senior = features.get('is_senior', False)
    llm_plus_ir = features.get('llm_plus_ir', False)
    has_research = features.get('has_research', False)
    # v3 new signals
    shipped_domain = features.get('shipped_domain', False)
    tool_specificity = features.get('tool_specificity_count', 0)
    eval_ownership = features.get('eval_ownership', False)
    has_candidate_matching = features.get('has_candidate_matching', False)
    # v4 disqualifier signals
    stopped_coding = features.get('stopped_coding', False)
    closed_no_validation = features.get('closed_no_validation', False)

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
    notice_ok = notice_days <= 60

    location_ok = in_city or (in_india and relocate) or in_india

    # ----------------------------------------------------------------
    # Tier 5: Perfect match — DEEP domain signals, all boxes checked
    # v2: requires depth evidence, not just boolean presence
    # ----------------------------------------------------------------
    tier5_domain = (
        domain_hits >= 3           # broad coverage
        and (deep_ranking or deep_eval or deep_retrieval)  # deep in ≥1 area
        and has_eval               # evaluation framework
        and has_prod               # production deployment
    )
    tier5_quality = (
        (pre_llm >= 12 or pre_llm_domain >= 6)  # pre-LLM exp (domain-specific counts for less)
        and prod_co_months >= 24  # product company tenure
        and 3 <= yoe <= 14        # experience range (generous)
        and services_ratio < 0.15 # mostly product company career
    )
    tier5_context = (
        location_ok               # location fit
        and is_active             # recently active
        and not title_chaser
    )
    # v3 bonus: shipped a domain system + eval ownership = strong tier-5
    tier5_bonus = shipped_domain and (eval_ownership or eval_depth >= 3)

    # v4: someone who stopped coding (mgmt/architect, no recent hands-on) cannot be
    # tier-5 — JD explicitly disqualifies "moved into architecture/tech-lead, no code"
    if not stopped_coding:
        if (tier5_domain and tier5_quality and tier5_context) or \
           (tier5_bonus and tier5_domain and prod_co_months >= 12 and is_active):
            return 5

    # ----------------------------------------------------------------
    # Tier 4: Strong — one or two soft gaps
    # ----------------------------------------------------------------
    tier5_checks = [
        domain_hits >= 3,
        deep_ranking or deep_eval or deep_retrieval,
        has_eval,
        has_prod,
        pre_llm >= 12,
        prod_co_months >= 24,
        3 <= yoe <= 14,
        services_ratio < 0.15,
        location_ok,
        is_active,
        not title_chaser,
    ]
    n_passing = sum(tier5_checks)
    if n_passing >= 8:  # 8/11 = at most 3 gaps
        return 4

    # Tier 4 bonus: strong domain depth OR shipped + eval ownership
    strong_domain_depth = (
        (ranking_depth + eval_depth + retrieval_depth) >= 5
        and domain_hits >= 2
        and prod_co_months >= 12
        and has_tech_role
        and not title_chaser
        and services_ratio < 0.5
    )
    # v3: shipped a production system + good domain signals = tier-4 at minimum
    shipped_bonus = (
        shipped_domain
        and domain_hits >= 2
        and (eval_ownership or has_eval)
        and prod_co_months >= 12
    )
    if (strong_domain_depth and n_passing >= 6) or (shipped_bonus and n_passing >= 5):
        return 4

    # ----------------------------------------------------------------
    # Tier 3: Relevant — some domain signals, tech career
    # ----------------------------------------------------------------
    if (
        domain_hits >= 1
        and prod_co_months >= 12
        and has_tech_role
        and yoe >= 2
        and services_ratio < 0.6
    ):
        return 3

    # Tier 3 for LLM+IR combo (RAG builder pattern)
    if (
        llm_plus_ir
        and has_tech_role
        and prod_co_months >= 12
        and yoe >= 3
    ):
        return 3

    # ----------------------------------------------------------------
    # Tier 2: Adjacent — tech but wrong domain / services company
    # ----------------------------------------------------------------
    if has_tech_role and yoe >= 1:
        return 2

    # ----------------------------------------------------------------
    # Tier 1: Weak — tech role but very junior or domain-less
    # ----------------------------------------------------------------
    if has_tech_role and yoe < 1:
        return 1
    if has_tech_role and services_ratio > 0.5 and domain_hits == 0:
        return 1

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

    print("Generating labels (v2 depth-aware)...")
    all_labels = {}
    tier_counts = Counter()

    for cand_line in tqdm(open(DATA_FILE, encoding='utf-8'), total=n, desc='Labeling'):
        cand_line = cand_line.strip()
        if not cand_line:
            continue
        cand = json.loads(cand_line)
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

    print(f"\nLabel distribution (v2):")
    for tier in sorted(tier_counts.keys(), reverse=True):
        count = tier_counts[tier]
        bar = '#' * (count // 100)
        print(f"  Tier {tier}: {count:6,}  {bar}")

    import json as json_mod
    Path(OUTPUT_LABELS).parent.mkdir(exist_ok=True)
    with open(OUTPUT_LABELS, 'w') as f:
        json_mod.dump(all_labels, f)
    print(f"\nSaved {len(all_labels):,} labels to {OUTPUT_LABELS}")

    # Create balanced training set
    # Include ALL high-tier (rare), sample lower tiers generously
    import random
    random.seed(42)

    by_tier = {t: [cid for cid, tier in all_labels.items() if tier == t]
               for t in range(6)}

    balanced = {}

    # All tier 5 and 4 (rare — never sample them away)
    for tier in [5, 4]:
        for cid in by_tier[tier]:
            balanced[cid] = tier

    # All tier 3 (these are the tricky "relevant but not perfect" cases)
    for cid in by_tier[3]:
        balanced[cid] = 3

    # Sample lower tiers — need enough for discrimination
    tier_samples = [(2, 800), (1, 400), (0, 300)]  # standard balanced
    for tier, n_sample in tier_samples:
        pool = by_tier[tier]
        sampled = random.sample(pool, min(n_sample, len(pool)))
        for cid in sampled:
            balanced[cid] = tier

    with open(OUTPUT_LABELS_BALANCED, 'w') as f:
        json_mod.dump(balanced, f)

    # Also create a LARGE training set (4x more data) for better margin learning
    large = {}
    for tier in [5, 4, 3]:
        for cid in by_tier[tier]:
            large[cid] = tier
    large_samples = [(2, 5000), (1, 1000), (0, 2000)]
    for tier, n_sample in large_samples:
        pool = by_tier[tier]
        sampled = random.sample(pool, min(n_sample, len(pool)))
        for cid in sampled:
            large[cid] = tier
    OUTPUT_LARGE = './eval/labels_large.json'
    with open(OUTPUT_LARGE, 'w') as f:
        json_mod.dump(large, f)
    large_dist = Counter(large.values())
    print(f"\nLarge training set: {len(large):,} labels")
    for tier in sorted(large_dist.keys(), reverse=True):
        print(f"  Tier {tier}: {large_dist[tier]:,}")
    print(f"Saved to {OUTPUT_LARGE}")

    balanced_dist = Counter(balanced.values())
    print(f"\nBalanced training set: {len(balanced):,} labels")
    for tier in sorted(balanced_dist.keys(), reverse=True):
        print(f"  Tier {tier}: {balanced_dist[tier]:,}")
    print(f"\nSaved to {OUTPUT_LABELS_BALANCED}")
    print("\nNext: python train_ltr.py --labels ./eval/labels_balanced.json")


if __name__ == '__main__':
    main()
