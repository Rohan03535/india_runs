"""
Reasoning string generator — v2.

CRITICAL RULE: Every claim MUST come from extracted features.
Never invent. Never hallucinate.

The reasoning is composed from three sources:
  1. Profile facts (title, company, YOE, location)
  2. Evidence quotes (verbatim sentences from career descriptions)
  3. Behavioral signals (availability, activity)

Stage 4 checks:
  [1] Specific facts from profile
  [2] JD connection (not just generic praise)
  [3] Honest concerns where gaps exist
  [4] No hallucination
  [5] Variation across candidates
  [6] Rank consistency (tone matches position)

Tiers by rank:
  Rank 1-20:  Lead with top strengths + quote. Mention any concerns.
  Rank 21-60: Balance strengths and gaps.
  Rank 61-100: Be honest about why they're at the bottom of the shortlist.
"""

from typing import Optional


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

    # ---- Anchor ----
    anchor = f"{yoe:.0f}-yr {title}"
    if company:
        anchor += f" ({company})"

    # ---- Positive signals ----
    positives = []

    # Domain signals with evidence quotes when available
    if features.get('has_ranking') and features.get('has_eval_fw'):
        if quotes:
            q = quotes[0][:100]
            positives.append(f"ranking + eval framework (\"{q}\")")
        else:
            positives.append("learning-to-rank + evaluation framework (NDCG/MRR/MAP)")

    elif features.get('has_ranking'):
        positives.append("learning-to-rank / ranking system experience")

    elif features.get('has_retrieval') and features.get('has_eval_fw'):
        if quotes:
            q = quotes[0][:100]
            positives.append(f"retrieval + eval (\"{q}\")")
        else:
            positives.append("information retrieval with evaluation rigor")

    if features.get('has_retrieval') and features.get('has_vector_db'):
        positives.append("production retrieval + vector DB stack")
    elif features.get('has_retrieval') and not features.get('has_ranking'):
        positives.append("search/information retrieval experience")

    if features.get('has_recsys') and 'recommendation' not in ' '.join(positives):
        if len(quotes) > 1:
            q = quotes[1][:80]
            positives.append(f"recommendation system (\"{q}\")")
        else:
            positives.append("recommendation/personalization system experience")

    if features.get('has_embeddings') and not any('retrieval' in p for p in positives):
        positives.append("embedding/semantic search experience")

    # Pre-LLM ML experience
    pre_llm = features.get('pre_llm_ml_months', 0)
    if pre_llm >= 36:
        positives.append(f"{pre_llm // 12}yr ML background pre-LLM era (genuine foundations)")
    elif pre_llm >= 18:
        positives.append(f"{pre_llm}mo pre-LLM ML experience")

    # Product company tenure
    prod_co = features.get('product_company_months', 0)
    if prod_co >= 48:
        positives.append(f"{prod_co // 12}yr at product companies")
    elif prod_co >= 24 and company_quality >= 0.8:
        positives.append(f"{prod_co // 12}yr at strong product companies")

    # Location
    if features.get('in_target_city'):
        positives.append("based in target city (no relocation needed)")
    elif features.get('in_india') and features.get('willing_to_relocate'):
        positives.append("India-based, willing to relocate")

    # ---- Concerns ----
    concerns = []

    if features.get('is_fundamentally_nontech'):
        concerns.append("non-technical role background — no ML evidence in career prose")
    if features.get('services_only'):
        concerns.append("consulting-only career (TCS/Infosys/Wipro) — explicit JD disqualifier")
    if features.get('cv_speech_primary'):
        concerns.append("primary expertise in CV/speech, not NLP/IR/ranking")
    if features.get('is_title_chaser'):
        concerns.append("title-chasing pattern (frequent short stints)")
    if not features.get('in_india') and not features.get('willing_to_relocate'):
        concerns.append("outside India and not open to relocation")
    if features.get('domain_count', 0) == 0 and not features.get('is_fundamentally_nontech'):
        concerns.append("no IR/ranking/recsys signals found in career prose")

    # YOE concern
    yoe_val = features.get('yoe', 0)
    if yoe_val < 3:
        concerns.append(f"only {yoe_val:.0f} yrs experience (JD prefers 5-9)")
    elif yoe_val > 14:
        concerns.append(f"{yoe_val:.0f} yrs exp — may have overspecialized past hands-on coding")

    # ---- Behavioral note ----
    if behavioral_mult >= 1.1:
        avail = "high platform engagement and availability"
    elif behavioral_mult >= 0.85:
        avail = "reasonable engagement"
    elif behavioral_mult >= 0.65:
        avail = "moderate availability signals"
    else:
        avail = "low availability (inactive or low response rate)"

    # ---- Compose by rank tier ----
    if rank_pos <= 20 and positives:
        # Strong positive framing
        signal_str = "; ".join(positives[:3])
        base = f"{anchor} — {signal_str}."
        if concerns:
            base += f" Minor concern: {concerns[0]}."
        base += f" {avail.capitalize()}."

    elif rank_pos <= 60:
        # Balanced
        base = f"{anchor}."
        if positives:
            base += f" Strengths: {'; '.join(positives[:2])}."
        if concerns:
            base += f" Concerns: {'; '.join(concerns[:2])}."
        base += f" {avail.capitalize()}."

    else:
        # Honest about lower placement
        base = f"{anchor}."
        if positives:
            base += f" Some relevant signals: {positives[0]}."
        if concerns:
            base += f" Concerns: {'; '.join(concerns[:2])}."
        elif not positives:
            base += " Included based on engagement signals despite limited domain match."
        base += f" {avail.capitalize()} — at lower rank due to {'stronger alternatives available' if not concerns else 'concerns above'}."

    return base[:460]
