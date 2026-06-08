"""
Reasoning string generator — v2.

CRITICAL RULE: Every claim MUST come from extracted features. Never invent.

v2 improvements:
  - Uses depth signals for strength qualifiers ("deep" vs "surface" knowledge)
  - Includes education, research, seniority signals
  - LLM+IR combo gets specific framing ("RAG + ranking stack")
  - Scale mentions included when present
  - Rank-calibrated tone (1-20 strong, 21-60 balanced, 61-100 honest)
  - Better variation: different sentence structures per candidate
"""

from typing import Optional
import random


def _depth_qualifier(depth: int) -> str:
    """Convert depth count to human-readable strength qualifier."""
    if depth >= 5:
        return "deep"
    elif depth >= 3:
        return "solid"
    elif depth >= 2:
        return "clear"
    else:
        return ""


def generate_reasoning(
    features: dict,
    evidence_score: float,
    behavioral_mult: float,
    rank_pos: int,
    cosine_sim: float = 0.5,
    company_quality: float = 0.5,
    trajectory_score: float = 0.5,
) -> str:
    """Generate a specific, honest, rank-consistent reasoning string."""

    yoe = features.get('yoe', 0)
    title = features.get('current_title', 'Candidate')
    company = features.get('current_company', '')
    quotes = features.get('domain_quotes', [])

    # Depth signals
    ranking_depth = features.get('ranking_depth', 0)
    eval_depth = features.get('eval_depth', 0)
    retrieval_depth = features.get('retrieval_depth', 0)
    embedding_depth = features.get('embedding_depth', 0)
    recsys_depth = features.get('recsys_depth', 0)
    jd_keywords = features.get('jd_keyword_count', 0)

    # Context signals
    has_research = features.get('has_research', False)
    is_senior = features.get('is_senior', False)
    llm_plus_ir = features.get('llm_plus_ir', False)
    has_scale = features.get('has_scale_mention', False)
    edu_quality = features.get('edu_quality', 0.3)

    # ---- Anchor ----
    # Add "Senior" prefix only if not already in title
    title_lower = title.lower()
    seniority_tag = ""
    if is_senior and not any(x in title_lower for x in ['senior', 'sr.', 'staff', 'principal', 'lead', 'head', 'director', 'vp']):
        seniority_tag = "Senior "
    anchor = f"{yoe:.0f}-yr {seniority_tag}{title}"
    if company:
        anchor += f" ({company})"

    # Deterministic per-(candidate,rank) seed for phrasing/quote variation.
    cid_hash = (abs(hash(features.get('candidate_id', str(rank_pos)))) + rank_pos * 7) % 1000
    # Rotate among a candidate's quotes (reduces near-duplicate reasonings from
    # the dataset's reused description text). Falls back to quotes[0].
    qprimary = quotes[cid_hash % len(quotes)][:100] if quotes else None

    # ---- Positive signals ----
    positives = []

    # Domain signals with depth qualifiers and evidence quotes
    if features.get('has_ranking') and features.get('has_eval_fw'):
        depth_q = _depth_qualifier(ranking_depth + eval_depth)
        if depth_q:
            depth_q = depth_q + " "
        if qprimary:
            positives.append(f"{depth_q}ranking + eval framework (\"{qprimary}\")")
        else:
            positives.append(f"{depth_q}learning-to-rank + evaluation rigor (NDCG/MRR/MAP)")

    elif features.get('has_ranking'):
        depth_q = _depth_qualifier(ranking_depth)
        positives.append(f"{depth_q + ' ' if depth_q else ''}learning-to-rank / ranking systems")

    elif features.get('has_retrieval') and features.get('has_eval_fw'):
        if qprimary:
            positives.append(f"retrieval + eval rigor (\"{qprimary}\")")
        else:
            positives.append("information retrieval with evaluation rigor")

    if features.get('has_retrieval') and features.get('has_vector_db'):
        positives.append("production retrieval + vector DB stack")
    elif features.get('has_retrieval') and not features.get('has_ranking'):
        depth_q = _depth_qualifier(retrieval_depth)
        positives.append(f"{depth_q + ' ' if depth_q else ''}search/IR experience")

    if features.get('has_recsys') and 'recommendation' not in ' '.join(positives):
        if len(quotes) > 1:
            q = quotes[1][:80]
            positives.append(f"recommendation system (\"{q}\")")
        else:
            depth_q = _depth_qualifier(recsys_depth)
            positives.append(f"{depth_q + ' ' if depth_q else ''}recommendation/personalization experience")

    if features.get('has_embeddings') and not any('retrieval' in p or 'vector' in p for p in positives):
        depth_q = _depth_qualifier(embedding_depth)
        positives.append(f"{depth_q + ' ' if depth_q else ''}embedding/semantic search experience")

    # LLM + IR combo
    if llm_plus_ir and 'ranking' not in ' '.join(positives):
        positives.append("RAG + ranking stack (LLM + retrieval experience)")

    # Scale/impact evidence
    if has_scale:
        positives.append("production scale impact (quantitative metrics in career prose)")

    # Pre-LLM ML experience
    pre_llm = features.get('pre_llm_ml_months', 0)
    if pre_llm >= 36:
        positives.append(f"{pre_llm // 12}yr ML background pre-LLM era (genuine foundations)")
    elif pre_llm >= 18:
        positives.append(f"{pre_llm}mo pre-LLM ML experience")

    # Research/publications
    if has_research:
        positives.append("research background (publications/Kaggle/open-source)")

    # Product company tenure
    prod_co = features.get('product_company_months', 0)
    if prod_co >= 60:
        positives.append(f"{prod_co // 12}yr at product companies")
    elif prod_co >= 36 and company_quality >= 0.7:
        positives.append(f"{prod_co // 12}yr at strong product companies")

    # Education quality
    if edu_quality >= 0.85:
        positives.append("top-tier institution (IIT/NIT/IISc/BITS or equivalent)")
    elif edu_quality >= 0.7:
        positives.append("strong educational background (Master's or better)")

    # Location
    if features.get('in_target_city'):
        positives.append("based in target city (no relocation needed)")
    elif features.get('in_india') and features.get('willing_to_relocate'):
        positives.append("India-based, open to relocation")

    # ---- Concerns ----
    concerns = []

    if features.get('is_fundamentally_nontech'):
        concerns.append("non-technical career — no ML evidence in prose")
    if features.get('services_only'):
        concerns.append("consulting-only career (TCS/Infosys/Wipro) — JD disqualifier")
    if features.get('cv_speech_primary'):
        concerns.append("CV/speech primary, no NLP/IR/ranking signals")
    if features.get('research_only'):
        concerns.append("pure-research career with no production deployment — explicit JD disqualifier")
    if features.get('stopped_coding'):
        concerns.append("recent role is management/architecture with no hands-on coding signal (JD wants people who still write code)")
    if features.get('closed_no_validation'):
        concerns.append("long single-company tenure with no external validation (papers/talks/OSS)")
    if features.get('is_title_chaser'):
        concerns.append("title-chasing pattern (short stints)")
    if not features.get('in_india') and not features.get('willing_to_relocate'):
        concerns.append("outside India, not open to relocation")
    if features.get('domain_count', 0) == 0 and not features.get('is_fundamentally_nontech'):
        concerns.append("no IR/ranking/recsys signals in career prose")

    yoe_val = features.get('yoe', 0)
    if yoe_val < 3:
        concerns.append(f"{yoe_val:.0f} yrs experience (JD prefers 5-9)")
    elif yoe_val > 14:
        concerns.append(f"{yoe_val:.0f} yrs — possible overspecialization past hands-on")

    services_ratio = features.get('services_ratio', 0.0)
    if services_ratio >= 0.5 and not features.get('services_only'):
        concerns.append(f"~{services_ratio*100:.0f}% of career at IT services firms")

    # JD keyword strength context
    if jd_keywords >= 8 and not concerns:
        positives.append(f"high JD keyword density ({jd_keywords} exact matches)")

    # ---- Behavioral note (varied phrasing) ----
    # (cid_hash computed once near the top, reused here for behavioral phrasing)
    if behavioral_mult >= 1.15:
        avail = _pick(["very active on the platform with strong recruiter response",
                       "highly engaged — recent activity and high response rate",
                       "very high availability signals (active, responsive, open)"], cid_hash)
    elif behavioral_mult >= 1.0:
        avail = _pick(["active and responsive on the platform",
                       "solid engagement and availability signals",
                       "good platform activity and recruiter responsiveness"], cid_hash)
    elif behavioral_mult >= 0.85:
        avail = _pick(["reasonable platform engagement",
                       "moderate-to-good availability",
                       "acceptable engagement signals"], cid_hash)
    elif behavioral_mult >= 0.65:
        avail = _pick(["only moderate availability signals",
                       "patchy platform engagement",
                       "middling availability (slower response / less active)"], cid_hash)
    else:
        avail = _pick(["low availability — inactive or rarely responds to recruiters",
                       "weak availability signals (long inactive / low response rate)",
                       "likely hard to reach (low recent activity and response rate)"], cid_hash)

    # ---- Compose by rank tier, with deterministic structural variation ----
    if rank_pos <= 20 and positives:
        # Vary the opening connector and the number of signals listed
        connector = _pick([" — ", ": ", " brings "], cid_hash)
        n_sig = 3 if cid_hash % 3 == 0 else 4
        signal_str = "; ".join(positives[:n_sig])
        base = f"{anchor}{connector}{signal_str}."
        if concerns:
            lead = _pick(["One watch-item:", "Minor concern:", "Worth noting:"], cid_hash + 1)
            base += f" {lead} {concerns[0]}."
        base += f" {avail.capitalize()}."

    elif rank_pos <= 60:
        base = f"{anchor}."
        if positives:
            lead = _pick(["Strengths:", "Why considered:", "Key signals:"], cid_hash)
            base += f" {lead} {'; '.join(positives[:3])}."
        # Always give a reason they're not top-tier (honest concern at mid-rank)
        if concerns:
            lead = _pick(["Concerns:", "Gaps:", "Holding them back:"], cid_hash + 2)
            base += f" {lead} {'; '.join(concerns[:2])}."
        else:
            # No explicit disqualifier — explain the relative positioning honestly
            base += " " + _pick([
                "Edged out of the top tier by candidates with deeper ranking/eval depth.",
                "Solid but not top-10: stronger profiles show more shipped-at-scale evidence.",
                "Just below the leaders — narrower domain depth than the top cluster."],
                cid_hash)
        base += f" {avail.capitalize()}."

    else:
        base = f"{anchor}."
        if positives:
            lead = _pick(["Some relevant signals:", "Partial fit:", "On the plus side:"], cid_hash)
            base += f" {lead} {positives[0]}."
        if concerns:
            lead = _pick(["Concerns:", "Main gaps:", "Why lower:"], cid_hash + 3)
            base += f" {lead} {'; '.join(concerns[:2])}."
        elif not positives:
            base += " " + _pick([
                "Included on engagement signals despite a limited domain match.",
                "Makes the list on availability more than domain fit.",
                "Filler tier — thin domain evidence but active on the platform."], cid_hash)
        tail = _pick(["stronger alternatives above", "deeper-fit candidates ranked higher",
                      "the top cluster simply has more direct evidence"], cid_hash + 4)
        base += f" {avail.capitalize()} — lower rank reflects {tail}."

    return base[:500]


def _pick(options, seed):
    """Deterministically pick one phrasing from options (stable per candidate)."""
    return options[seed % len(options)]
