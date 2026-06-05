"""
Reasoning string generator.

CRITICAL DESIGN RULE: every claim in the output MUST come from the extracted
features — never invented. This ensures:
  - No hallucination (Stage 4 check: "every claim corresponds to something
    actually in the candidate's profile")
  - Rank consistency (tone matches position — Stage 4 check)
  - Variation (each string is composed from that candidate's actual evidence)
  - Specificity (references real quotes from career prose)

The reasoning is built in three layers:
  1. Anchor — who they are (title, company, YOE)
  2. Signals — the evidence that drove the score (up to 3 positives)
  3. Concerns — honest gaps that limited the score
  4. Availability — behavioral status
"""


def generate_reasoning(features, evidence_score, behavioral_mult, rank_pos, cosine_sim=0.0):
    """
    Generate a 1-2 sentence reasoning string for this candidate at this rank.

    Args:
        features: dict from extract_features()
        evidence_score: float from compute_evidence_score()
        behavioral_mult: float from compute_behavioral_multiplier()
        rank_pos: int, 1-indexed rank position
        cosine_sim: float, semantic similarity to JD

    Returns:
        str, max ~400 chars
    """
    yoe = features.get('yoe', 0)
    title = features.get('current_title', 'Candidate')
    company = features.get('current_company', '')
    quotes = features.get('domain_quotes', [])

    # ---- Anchor -------------------------------------------------------------
    anchor = f"{yoe:.0f}-yr {title}"
    if company:
        anchor += f" ({company})"

    # ---- Positive signals (drawn from evidence) ----------------------------
    positives = []

    if features.get('has_ranking') and features.get('has_eval_fw'):
        if quotes:
            positives.append(f"ranking + eval rigor (\"{quotes[0][:90]}\")")
        else:
            positives.append("ranking system experience with evaluation framework (NDCG/MRR)")

    elif features.get('has_ranking'):
        positives.append("learning-to-rank / ranking system experience")

    if features.get('has_retrieval') and features.get('has_vector_db'):
        positives.append("production retrieval + vector DB stack")
    elif features.get('has_retrieval'):
        positives.append("search/information retrieval system experience")

    if features.get('has_recsys') and 'recommendation' not in ' '.join(positives):
        positives.append("recommendation system background")

    if features.get('has_embeddings') and not features.get('has_retrieval'):
        positives.append("embeddings/semantic search experience")

    pre_llm = features.get('pre_llm_ml_months', 0)
    if pre_llm >= 24 and not any('pre' in p or 'before' in p for p in positives):
        positives.append(f"{pre_llm // 12}yr ML before LLM era")
    elif pre_llm >= 12:
        positives.append(f"{pre_llm}mo ML before LLM era")

    prod_co = features.get('product_company_months', 0)
    if prod_co >= 36 and not any('product' in p for p in positives):
        positives.append(f"{prod_co // 12}yr product-company tenure")

    if features.get('in_target_city'):
        positives.append("in target city")

    # ---- Concerns (honest — matches rank) ----------------------------------
    concerns = []

    if features.get('is_fundamentally_nontech'):
        concerns.append("non-technical role background (no ML evidence in career prose)")
    if features.get('services_only'):
        concerns.append("consulting-only career — JD explicit disqualifier")
    if features.get('cv_speech_primary'):
        concerns.append("primary expertise CV/speech, not NLP/IR")
    if features.get('is_title_chaser'):
        concerns.append("title-chasing pattern (short average tenure)")
    if not features.get('in_india') and not features.get('willing_to_relocate'):
        concerns.append("outside India, not open to relocation")
    if features.get('domain_count', 0) == 0 and not features.get('is_fundamentally_nontech'):
        concerns.append("no IR/ranking/recsys signals in career prose")

    # ---- Behavioral note ---------------------------------------------------
    if behavioral_mult >= 1.05:
        behavioral = "high platform engagement"
    elif behavioral_mult >= 0.85:
        behavioral = "reasonable engagement"
    elif behavioral_mult >= 0.65:
        behavioral = "moderate availability signals"
    else:
        behavioral = "low availability (inactive/low response rate)"

    # ---- Compose -----------------------------------------------------------
    # Tone calibration by rank:
    # Rank 1-15: lead with strengths
    # Rank 16-50: strengths first, concerns second
    # Rank 51-100: concerns more prominent, or explain why included

    if rank_pos <= 50 and positives:
        signal_str = "; ".join(positives[:3])
        base = f"{anchor} — {signal_str}."
        if concerns:
            base += f" Concern: {concerns[0]}."
        base += f" {behavioral.capitalize()}."
    elif positives and not concerns:
        base = f"{anchor} — {'; '.join(positives[:2])}. {behavioral.capitalize()}."
    elif concerns and not positives:
        base = f"{anchor}. Below threshold: {'; '.join(concerns[:2])}. {behavioral.capitalize()}."
    else:
        base = f"{anchor}."
        if positives:
            base += f" Some relevant signals: {positives[0]}."
        if concerns:
            base += f" Concerns: {'; '.join(concerns[:2])}."
        base += f" {behavioral.capitalize()}."

    return base[:450]
