"""
Interpretable weighted evidence scorer.

Implements the JD's explicit requirements as a transparent weighted sum.
Every weight can be traced to a specific JD statement.
No black boxes — each component can be explained in one sentence.

Weight rationale (from JD):
  domain_fit     0.30  — "own the intelligence layer… ranking, retrieval, matching"
  eval_framework 0.22  — "designing evaluation frameworks… NDCG, MRR, MAP, offline-online"
  prod_deploy    0.18  — "shipped at least one end-to-end ranking/search/rec system"
  pre_llm_ml     0.15  — "understood retrieval and ranking before it became fashionable"
  prod_company   0.10  — explicit disqualifier: "only worked at consulting firms"
  experience     0.05  — "5-9 years (see what we mean below)" — soft range
"""


def compute_evidence_score(features):
    """
    Compute an interpretable evidence score from extracted features.
    Returns float in [0, 1].
    """

    # ------------------------------------------------------------------ #
    #  Component 1: Domain fit                                            #
    #  How many of the 5 core IR/ranking/recsys signals appear in prose? #
    #  v2: also uses depth (count of matched patterns, not just boolean)  #
    # ------------------------------------------------------------------ #
    domain_hits = sum([
        features['has_retrieval'],
        features['has_ranking'],
        features['has_recsys'],
        features['has_embeddings'],
        features['has_vector_db'],
    ])
    # Progressive reward: each additional signal adds value
    if domain_hits == 0:
        domain_score = 0.0
    elif domain_hits == 1:
        domain_score = 0.30
    elif domain_hits == 2:
        domain_score = 0.55
    elif domain_hits == 3:
        domain_score = 0.75
    elif domain_hits == 4:
        domain_score = 0.90
    else:  # 5
        domain_score = 1.0

    # Depth bonus: deep pattern matches in ranking/eval indicate strong expertise
    ranking_depth = features.get('ranking_depth', 0)
    eval_depth = features.get('eval_depth', 0)
    retrieval_depth = features.get('retrieval_depth', 0)
    total_depth = ranking_depth + eval_depth + retrieval_depth
    if total_depth >= 8:
        domain_score = min(1.0, domain_score + 0.10)
    elif total_depth >= 5:
        domain_score = min(1.0, domain_score + 0.06)
    elif total_depth >= 3:
        domain_score = min(1.0, domain_score + 0.03)

    # ------------------------------------------------------------------ #
    #  Component 2: Evaluation framework                                  #
    #  JD says "if you've never thought about how to evaluate a ranking   #
    #  system rigorously, this role will be very painful" — must-have.   #
    # ------------------------------------------------------------------ #
    eval_score = 1.0 if features['has_eval_fw'] else 0.0

    # ------------------------------------------------------------------ #
    #  Component 3: Production deployment                                 #
    #  "shipped at least one end-to-end ranking/search/rec system to      #
    #  real users at meaningful scale"                                    #
    # ------------------------------------------------------------------ #
    prod_score = 1.0 if features['has_prod_deploy'] else 0.15

    # ------------------------------------------------------------------ #
    #  Component 4: Pre-LLM ML experience                                 #
    #  "people who understood retrieval and ranking before it became       #
    #  fashionable" — signals genuine ML background, not bandwagon        #
    # ------------------------------------------------------------------ #
    pre_llm = features['pre_llm_ml_months']
    if pre_llm >= 36:
        pre_llm_score = 1.0
    elif pre_llm >= 24:
        pre_llm_score = 0.85
    elif pre_llm >= 12:
        pre_llm_score = 0.65
    elif pre_llm >= 6:
        pre_llm_score = 0.40
    elif pre_llm > 0:
        pre_llm_score = 0.20
    else:
        pre_llm_score = 0.0

    # ------------------------------------------------------------------ #
    #  Component 5: Product company experience                            #
    #  Explicit JD disqualifier: "only worked at consulting firms"        #
    #  Positive: "4-5 years in applied ML/AI roles at product companies"  #
    # ------------------------------------------------------------------ #
    prod_co_months = features['product_company_months']
    if prod_co_months >= 48:
        prod_co_score = 1.0
    elif prod_co_months >= 36:
        prod_co_score = 0.85
    elif prod_co_months >= 24:
        prod_co_score = 0.70
    elif prod_co_months >= 12:
        prod_co_score = 0.50
    elif prod_co_months > 0:
        prod_co_score = 0.30
    else:
        prod_co_score = 0.0

    # ------------------------------------------------------------------ #
    #  Component 6: Experience band                                       #
    #  JD: "5–9 years (soft range, some hit senior judgment at 4)"       #
    #  Peak at 7 years, graceful falloff outside 4-11 range              #
    # ------------------------------------------------------------------ #
    yoe = features['yoe']
    if yoe <= 0:
        exp_score = 0.0
    elif yoe < 2:
        exp_score = 0.15
    elif yoe < 4:
        exp_score = 0.15 + 0.25 * ((yoe - 2) / 2)   # 0.15 → 0.40
    elif yoe < 5:
        exp_score = 0.40 + 0.30 * (yoe - 4)          # 0.40 → 0.70
    elif yoe <= 9:
        exp_score = 0.70 + 0.30 * ((yoe - 5) / 4)    # 0.70 → 1.0
    elif yoe <= 12:
        exp_score = 0.95                              # slightly past ideal
    elif yoe <= 15:
        exp_score = 0.90
    else:
        exp_score = max(0.50, 0.90 - 0.02 * (yoe - 15))

    # ------------------------------------------------------------------ #
    #  Weighted combination                                               #
    # ------------------------------------------------------------------ #
    score = (
        0.30 * domain_score +
        0.22 * eval_score +
        0.18 * prod_score +
        0.15 * pre_llm_score +
        0.10 * prod_co_score +
        0.05 * exp_score
    )

    # ------------------------------------------------------------------ #
    #  Disqualifier penalties (JD's "Things we explicitly do NOT want")   #
    # ------------------------------------------------------------------ #

    # Non-technical role entirely (HR, Marketing, Accounting, etc.)
    # These candidates have no business being ranked for an ML Engineer role
    if features.get('is_fundamentally_nontech', False):
        score *= 0.04

    # Entire career at IT services firms (TCS, Infosys, Wipro, etc.)
    # JD says this is a named disqualifier
    elif features.get('services_only', False):
        score *= 0.12

    # CV/speech/robotics primary without NLP/IR exposure
    if features.get('cv_speech_primary', False):
        score *= 0.30

    # v4: Pure research without production deployment (explicit JD disqualifier)
    if features.get('research_only', False):
        score *= 0.15

    # v4: Senior who stopped coding (management/architect, no recent hands-on)
    if features.get('stopped_coding', False):
        score *= 0.45

    # v4: 5+ years closed-source with no external validation (papers/talks/OSS)
    if features.get('closed_no_validation', False):
        score *= 0.70

    # Title-chasing pattern (switches every ~1.5 years for title bumps)
    if features.get('is_title_chaser', False):
        score *= 0.72

    # ------------------------------------------------------------------ #
    #  Small location bonus (tiebreaker only — sub-0.03)                  #
    # ------------------------------------------------------------------ #
    if features.get('in_target_city', False):
        score = min(1.0, score + 0.025)
    elif features.get('in_india', False) and features.get('willing_to_relocate', False):
        score = min(1.0, score + 0.010)

    return float(max(0.0, min(1.0, score)))
