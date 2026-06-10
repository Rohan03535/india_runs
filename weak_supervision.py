"""
weak_supervision.py — Snorkel-style consensus labeling with multiple labeling functions.

The core insight (from Snorkel / data-centric ML): a SINGLE labeling rule has
blind spots. By combining MULTIPLE independent labeling functions and learning a
weighted consensus, we get labels that are robust to any one function's errors —
and that generalize much better to the true human-built ground truth.

Each labeling function (LF) scores a candidate 0-5 based on a DIFFERENT view:
  LF1 (rules):      our depth-aware rule tier (the v3 compute_tier)
  LF2 (domain):     pure domain-evidence (depth-weighted, ignores behavioral)
  LF3 (pedigree):   company quality + education + seniority + trajectory
  LF4 (semantic):   BGE embedding similarity to the ideal-candidate profile
  LF5 (lexical):    BM25 + JD keyword density
  LF6 (shipped):    production-shipping evidence (the #1 JD requirement)

Consensus: weighted vote where each LF's weight reflects its agreement with the
others (high-agreement LFs are more trustworthy). Output is a soft tier in [0,5]
which we round for training labels but also keep as a continuous target.

Usage:
    python weak_supervision.py
    -> writes eval/labels_consensus.json (rounded) and eval/labels_soft.json (continuous)
"""

import json
import pickle
import sys
from pathlib import Path
from collections import Counter
from datetime import date

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'
REFERENCE_DATE = date(2026, 6, 5)


# ---------------------------------------------------------------------------
# Labeling Functions — each returns a tier estimate 0-5 (or -1 to abstain)
# ---------------------------------------------------------------------------

def lf_rules(feats, signals, honeypot):
    """LF1: The depth-aware rule-based tier (our v3 compute_tier)."""
    from auto_label import compute_tier
    return compute_tier(feats, signals, honeypot)


def lf_domain(feats, signals, honeypot):
    """LF2: Pure domain-evidence view. Ignores behavioral/location.
    Focuses ONLY on: do they have deep ranking/retrieval/recsys + eval + shipped?"""
    if honeypot or feats.get('is_fundamentally_nontech') or feats.get('services_only'):
        return 0
    if feats.get('cv_speech_primary') or feats.get('research_only'):
        return 0

    domain_hits = feats.get('domain_count', 0)
    ranking_depth = feats.get('ranking_depth', 0)
    eval_depth = feats.get('eval_depth', 0)
    retrieval_depth = feats.get('retrieval_depth', 0)
    embedding_depth = feats.get('embedding_depth', 0)
    has_eval = feats.get('has_eval_fw', False)
    shipped = feats.get('shipped_domain', False)
    eval_own = feats.get('eval_ownership', False)

    total_depth = ranking_depth + eval_depth + retrieval_depth + embedding_depth

    # Pure domain scoring
    if domain_hits >= 3 and has_eval and shipped and total_depth >= 6 and eval_own:
        return 5
    if domain_hits >= 3 and has_eval and (shipped or total_depth >= 5):
        return 4
    if domain_hits >= 2 and (has_eval or total_depth >= 3):
        return 3
    if domain_hits >= 1:
        return 2
    if feats.get('has_nlp_ir') or feats.get('has_any_tech_role'):
        return 1
    return 0


def lf_pedigree(feats, signals, honeypot, company_q, trajectory):
    """LF3: Pedigree view — company quality, education, seniority, trajectory.
    A different lens: would a recruiter be impressed by the resume's surface?"""
    if honeypot or feats.get('is_fundamentally_nontech'):
        return 0

    edu = feats.get('edu_quality', 0.3)
    senior = feats.get('is_senior', False)
    research = feats.get('has_research', False)
    prod_co = feats.get('product_company_months', 0)
    yoe = feats.get('yoe', 0)
    has_domain = feats.get('domain_count', 0) >= 1
    has_tech = feats.get('has_any_tech_role', False)

    # Composite pedigree score
    score = 0.0
    score += company_q * 2.0       # 0-1.8
    score += edu * 1.5             # 0-1.5
    score += trajectory * 1.0      # 0-1.0
    score += 0.5 if senior else 0
    score += 0.5 if research else 0
    score += min(prod_co / 24, 1.0) * 0.5

    # Map composite (0-5.8) to tier, but gate by domain relevance
    if not has_tech:
        return 0
    if not has_domain:
        return min(2, int(score))  # cap non-domain at tier 2

    if score >= 4.0 and 3 <= yoe <= 14:
        return 5
    if score >= 3.2:
        return 4
    if score >= 2.2:
        return 3
    if score >= 1.2:
        return 2
    return 1


def lf_semantic(feats, signals, honeypot, semantic_score):
    """LF4: Semantic similarity view. How close is this profile to the JD,
    by dense embedding? semantic_score is the precomputed normalized cosine."""
    if honeypot or feats.get('is_fundamentally_nontech') or feats.get('services_only'):
        return 0

    has_tech = feats.get('has_any_tech_role', False)
    if not has_tech:
        return 0

    # semantic_score is normalized [0,1]; map to tier with domain gate
    domain_hits = feats.get('domain_count', 0)
    if semantic_score >= 0.85 and domain_hits >= 2:
        return 5
    if semantic_score >= 0.70 and domain_hits >= 1:
        return 4
    if semantic_score >= 0.55:
        return 3
    if semantic_score >= 0.40:
        return 2
    return 1


def lf_lexical(feats, signals, honeypot, bm25_score):
    """LF5: Lexical/keyword view. JD keyword density + BM25 rank.
    bm25_score is precomputed normalized [0,1]."""
    if honeypot or feats.get('is_fundamentally_nontech') or feats.get('services_only'):
        return 0

    jd_kw = feats.get('jd_keyword_count', 0)
    tool_spec = feats.get('tool_specificity_count', 0)
    has_tech = feats.get('has_any_tech_role', False)
    if not has_tech:
        return 0

    # Combine keyword density, tool specificity, and BM25
    signal = jd_kw + tool_spec * 1.5 + bm25_score * 8
    if signal >= 12 and jd_kw >= 5:
        return 5
    if signal >= 8:
        return 4
    if signal >= 5:
        return 3
    if signal >= 2:
        return 2
    return 1


def lf_shipped(feats, signals, honeypot):
    """LF6: Production-shipping view. The #1 JD requirement:
    'shipped at least one end-to-end ranking/search/rec system to real users'."""
    if honeypot or feats.get('is_fundamentally_nontech'):
        return 0

    shipped = feats.get('shipped_domain', False)
    shipped_depth = feats.get('shipped_domain_depth', 0)
    has_prod = feats.get('has_prod_deploy', False)
    has_scale = feats.get('has_scale_mention', False)
    domain_hits = feats.get('domain_count', 0)
    has_eval = feats.get('has_eval_fw', False)

    if not feats.get('has_any_tech_role', False):
        return 0

    # v4: stopped-coding caps at tier 3 (JD: senior who stopped coding = DQ)
    cap = 3 if feats.get('stopped_coding') else 5

    if shipped and shipped_depth >= 2 and has_scale and domain_hits >= 2 and has_eval:
        return min(5, cap)
    if shipped and (has_scale or domain_hits >= 2) and has_eval:
        return min(4, cap)
    if shipped or (has_prod and domain_hits >= 2):
        return 3
    if has_prod or domain_hits >= 1:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Consensus aggregation
# ---------------------------------------------------------------------------

def compute_consensus(lf_outputs, lf_weights):
    """
    Weighted average of LF outputs → soft tier.
    lf_outputs: list of tier estimates (0-5), -1 = abstain
    lf_weights: list of trust weights
    Returns (soft_tier, hard_tier).
    """
    total_w = 0.0
    weighted_sum = 0.0
    for tier, w in zip(lf_outputs, lf_weights):
        if tier < 0:  # abstain
            continue
        weighted_sum += tier * w
        total_w += w
    if total_w == 0:
        return 0.0, 0
    soft = weighted_sum / total_w
    return soft, int(round(soft))


def learn_lf_weights(all_lf_outputs):
    """
    Snorkel-style: estimate each LF's reliability from agreement with others.
    An LF that frequently agrees with the consensus is more trustworthy.

    all_lf_outputs: (N, num_lfs) array of tier estimates
    Returns: (num_lfs,) weight array
    """
    N, num_lfs = all_lf_outputs.shape

    # Iterative reweighting: start equal, update by agreement with weighted mean
    weights = np.ones(num_lfs)
    for iteration in range(5):
        # Weighted consensus per candidate
        consensus = (all_lf_outputs * weights[None, :]).sum(axis=1) / weights.sum()
        # Each LF's agreement = 1 / (1 + mean abs deviation from consensus)
        new_weights = np.zeros(num_lfs)
        for j in range(num_lfs):
            mad = np.abs(all_lf_outputs[:, j] - consensus).mean()
            new_weights[j] = 1.0 / (1.0 + mad)
        # Normalize
        weights = new_weights / new_weights.sum() * num_lfs
    return weights


def main():
    print("Loading artifacts...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(ARTIFACTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)
    honeypot_flags = np.load(ARTIFACTS / 'honeypot_flags.npy')
    company_scores = np.load(ARTIFACTS / 'company_scores.npy')
    trajectory_scores = np.load(ARTIFACTS / 'trajectory_scores.npy')

    n = len(candidate_ids)
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}

    # Precomputed semantic + lexical signals
    print("Loading semantic/lexical signals...")
    semantic_scores = np.full(n, 0.5, dtype=np.float32)
    if (ARTIFACTS / 'embeddings.npy').exists():
        from rank import JD_QUERY
        from sentence_transformers import SentenceTransformer
        emb = np.load(ARTIFACTS / 'embeddings.npy')
        model = SentenceTransformer(str(ARTIFACTS / 'bge-small'), local_files_only=True)
        jd_vec = model.encode([JD_QUERY], normalize_embeddings=True, convert_to_numpy=True)[0]
        cos = emb @ jd_vec
        semantic_scores = ((cos - cos.min()) / (cos.max() - cos.min())).astype(np.float32)

    bm25_scores = np.full(n, 0.3, dtype=np.float32)
    if (ARTIFACTS / 'bm25_index.pkl').exists():
        from src.bm25_recall import load_bm25_index, bm25_query, normalize_scores
        bm25 = load_bm25_index(str(ARTIFACTS / 'bm25_index.pkl'))
        if bm25:
            bm25_scores = normalize_scores(bm25_query(bm25))

    # Load signals (need redrob_signals per candidate)
    print("Loading candidate signals...")
    signals_map = {}
    with open(DATA_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cand = json.loads(line)
            signals_map[cand['candidate_id']] = cand.get('redrob_signals', {})

    # Run all labeling functions
    print("Running 6 labeling functions on 100K candidates...")
    LF_NAMES = ['rules', 'domain', 'pedigree', 'semantic', 'lexical', 'shipped']
    all_lf_outputs = np.zeros((n, len(LF_NAMES)), dtype=np.float32)

    for i in tqdm(range(n), desc='Labeling'):
        feats = all_features[i]
        cid = candidate_ids[i]
        signals = signals_map.get(cid, {})
        hp = bool(honeypot_flags[i])
        co = float(company_scores[i])
        tr = float(trajectory_scores[i])
        sem = float(semantic_scores[i])
        bm = float(bm25_scores[i])

        all_lf_outputs[i, 0] = lf_rules(feats, signals, hp)
        all_lf_outputs[i, 1] = lf_domain(feats, signals, hp)
        all_lf_outputs[i, 2] = lf_pedigree(feats, signals, hp, co, tr)
        all_lf_outputs[i, 3] = lf_semantic(feats, signals, hp, sem)
        all_lf_outputs[i, 4] = lf_lexical(feats, signals, hp, bm)
        all_lf_outputs[i, 5] = lf_shipped(feats, signals, hp)

    # Learn LF weights from agreement
    print("\nLearning labeling-function weights (Snorkel-style)...")
    lf_weights = learn_lf_weights(all_lf_outputs)
    print("LF trust weights:")
    for name, w in zip(LF_NAMES, lf_weights):
        bar = '#' * int(w * 20)
        print(f"  {name:<12} {w:.3f}  {bar}")

    # Compute consensus
    print("\nComputing consensus labels...")
    consensus_labels = {}
    soft_labels = {}
    consensus_dist = Counter()
    rescued = 0

    for i in range(n):
        soft, hard = compute_consensus(all_lf_outputs[i], lf_weights)
        cid = candidate_ids[i]
        f = all_features[i]

        # ---- Demonstrated-work rescue (the Hidden Workers fix) ----------------
        # The semantic & lexical LFs score by buzzword/embedding overlap, so a
        # candidate who PROVABLY shipped/owned domain work but describes it
        # plainly (no "RAG"/"Pinecone") gets unfairly dragged down. The JD is
        # explicit that demonstrated work outranks keyword density ("we care that
        # you've handled embedding drift... not the specific tech"). So provable
        # domain work sets a tier FLOOR that the surface LFs cannot pull below.
        # Honeypots / non-tech / services / research-only are NOT rescued.
        disqualified = (honeypot_flags[i] or f.get('is_fundamentally_nontech')
                        or f.get('services_only') or f.get('cv_speech_primary')
                        or f.get('research_only'))
        if not disqualified:
            shipped = f.get('shipped_domain', False)
            eval_eff = f.get('eval_ownership', False) or f.get('has_eval_fw', False)
            domain = f.get('domain_count', 0)
            eval_depth = f.get('eval_depth', 0)
            prod_co = f.get('product_company_months', 0)
            pre_llm = f.get('pre_llm_ml_months', 0)
            has_prod = f.get('has_prod_deploy', False)
            domain_depth = (f.get('ranking_depth', 0) + f.get('retrieval_depth', 0)
                            + f.get('recsys_depth', 0))
            # Shipped a domain system + eval + product-co tenure -> floor tier 5
            if shipped and eval_eff and domain >= 3 and prod_co >= 24:
                new = max(hard, 5)
            # PLAIN-LANGUAGE shipped (the Hidden Tier-5 fix): deep demonstrated domain
            # work described WITHOUT the "shipped/launched" verb (e.g. "Built a
            # recommendation system serving 10M users", "owns the eval harness"). The
            # shipped_domain regex misses these, so genuine tier-5s were capped at 4
            # and the LTR learned to bury them (#64-127 vs gold tier-5). Gated hard
            # on domain breadth+depth+tenure+pre-LLM so keyword-stuffed traps (which
            # have domain_count~0) cannot pass. Validated on the independent gold set.
            elif (eval_eff and has_prod and domain >= 4 and domain_depth >= 3
                  and prod_co >= 36 and pre_llm >= 24):
                new = max(hard, 5)
            # Deep eval + broad domain at a product co (plain-language strong) -> floor 4
            elif domain >= 4 and eval_depth >= 3 and eval_eff and prod_co >= 24:
                new = max(hard, 4)
            else:
                new = hard
            if new != hard:
                rescued += 1
                hard = new

        consensus_labels[cid] = hard
        soft_labels[cid] = round(float(max(soft, hard - 0.5)), 3)
        consensus_dist[hard] += 1

    print(f"  Demonstrated-work rescue lifted {rescued:,} plain-language candidates")

    print("\nConsensus label distribution:")
    for tier in sorted(consensus_dist.keys(), reverse=True):
        count = consensus_dist[tier]
        bar = '#' * (count // 100)
        print(f"  Tier {tier}: {count:6,}  {bar}")

    # Save
    with open('./eval/labels_consensus.json', 'w') as f:
        json.dump(consensus_labels, f)
    with open('./eval/labels_soft.json', 'w') as f:
        json.dump(soft_labels, f)

    # Agreement analysis: where do LFs disagree most? (boundary cases)
    lf_std = all_lf_outputs.std(axis=1)
    high_disagreement = (lf_std > 1.5).sum()
    print(f"\nHigh-disagreement candidates (LF std > 1.5): {high_disagreement:,}")
    print("  (these are the boundary cases — hard negatives/positives)")

    # Save disagreement scores for hard-negative mining
    np.save(ARTIFACTS / 'lf_disagreement.npy', lf_std.astype(np.float32))
    np.save(ARTIFACTS / 'lf_outputs.npy', all_lf_outputs)

    print("\nSaved:")
    print("  eval/labels_consensus.json — rounded consensus tiers")
    print("  eval/labels_soft.json — continuous soft tiers")
    print("  artifacts/lf_disagreement.npy — for hard-negative mining")

    # Build balanced training set from consensus
    print("\nBuilding consensus balanced training set...")
    import random
    random.seed(42)
    by_tier = {t: [cid for cid, tier in consensus_labels.items() if tier == t]
               for t in range(6)}
    balanced = {}
    for tier in [5, 4, 3]:
        for cid in by_tier[tier]:
            balanced[cid] = tier
    for tier, n_sample in [(2, 800), (1, 400), (0, 300)]:
        pool = by_tier[tier]
        sampled = random.sample(pool, min(n_sample, len(pool)))
        for cid in sampled:
            balanced[cid] = tier
    with open('./eval/labels_consensus_balanced.json', 'w') as f:
        json.dump(balanced, f)
    print(f"  eval/labels_consensus_balanced.json — {len(balanced):,} labels")
    print(f"  Tier dist: {dict(Counter(balanced.values()))}")


if __name__ == '__main__':
    main()
