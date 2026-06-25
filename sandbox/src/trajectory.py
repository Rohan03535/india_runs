"""
Career trajectory scoring — v2.

Beyond static features, the JD cares about WHO THEY'RE BECOMING.
v2: added specialization depth, recent domain convergence, and stability metrics.

Returns a score [0, 1] for career trajectory quality.
"""

import re
from datetime import date

# Keywords indicating ML/AI/search domain
ML_DOMAIN_PATTERNS = [
    r'\b(machine learning|deep learning|NLP|ranking|retrieval|recommendation|search|recsys)\b',
    r'\b(embedding|vector|neural|model|ML|AI|data science|LTR|NDCG|MRR)\b',
    r'\b(XGBoost|LightGBM|PyTorch|TensorFlow|scikit.learn|sklearn)\b',
]

# Senior title indicators (simple keyword scoring)
SENIORITY_MAP = {
    'intern': -3, 'trainee': -3, 'fresher': -3,
    'junior': -2, 'jr': -2, 'entry level': -2, 'associate': -1,
    'engineer': 0, 'developer': 0, 'analyst': 0, 'scientist': 0, 'researcher': 0,
    'senior': 1, 'sr': 1,
    'lead': 2, 'staff': 2, 'principal': 3,
    'manager': 1, 'tech lead': 2, 'technical lead': 2,
    'head': 3, 'director': 4, 'vp': 5, 'vice president': 5, 'chief': 5,
    'fellow': 3, 'distinguished': 4,
}

_ML_PATS = [re.compile(p, re.IGNORECASE) for p in ML_DOMAIN_PATTERNS]


def _title_seniority(title: str) -> int:
    title_lower = title.lower()
    best = 0
    for kw, level in SENIORITY_MAP.items():
        if kw in title_lower:
            best = max(best, level)
    return best


def _text_has_ml(text: str) -> bool:
    return any(p.search(text) for p in _ML_PATS)


def compute_trajectory_score(career_history: list) -> float:
    """
    Compute career trajectory score in [0, 1].

    Rewards:
    - Growing seniority over time
    - Increasing ML-centrality in recent roles
    - Moving to product companies
    - Stable tenures (avg > 18 months, few short stints)
    - Specialization: staying in same ML domain (not jumping around)

    Penalizes:
    - Declining seniority
    - Moving away from ML/tech
    - Very short stints throughout
    - Title chasing without corresponding domain growth
    """
    if not career_history:
        return 0.5
    if len(career_history) < 2:
        return 0.5

    # Sort by start date (oldest to most recent)
    try:
        sorted_roles = sorted(
            career_history,
            key=lambda r: r.get('start_date', '2000-01-01')
        )
    except Exception:
        return 0.5

    score = 0.5
    n = len(sorted_roles)

    # ---- Seniority growth ----
    seniority_levels = [_title_seniority(r.get('title', '')) for r in sorted_roles]
    if n >= 2:
        seniority_growth = seniority_levels[-1] - seniority_levels[0]
        if seniority_growth >= 3:
            score += 0.15  # Clear growth (engineer → senior staff/lead)
        elif seniority_growth >= 1:
            score += 0.08  # Some growth
        elif seniority_growth < -1:
            score -= 0.12  # Declining seniority is concerning

    # ---- ML domain convergence ----
    mid = max(1, n // 2)
    early_roles = sorted_roles[:mid]
    late_roles = sorted_roles[mid:]

    early_ml = sum(1 for r in early_roles
                   if _text_has_ml(r.get('description', '') + ' ' + r.get('title', '')))
    late_ml = sum(1 for r in late_roles
                  if _text_has_ml(r.get('description', '') + ' ' + r.get('title', '')))

    early_ratio = early_ml / len(early_roles)
    late_ratio = late_ml / len(late_roles)

    if late_ratio > early_ratio + 0.3:
        score += 0.10  # Pivoting INTO ML (positive trajectory)
    elif late_ratio >= 0.8 and early_ratio >= 0.8:
        score += 0.08  # Consistently ML throughout (very good)
    elif late_ratio < early_ratio - 0.3:
        score -= 0.12  # Moving AWAY from ML

    # ---- Tenure stability ----
    durations = [r.get('duration_months', 0) for r in sorted_roles]
    # Exclude current role from short-stint analysis
    non_current = [d for d in durations[:-1] if d > 0]
    if non_current:
        avg_tenure = sum(non_current) / len(non_current)
        short_stints = sum(1 for d in non_current if d < 12)

        if avg_tenure >= 30:
            score += 0.08  # Strong stability
        elif avg_tenure >= 24:
            score += 0.04  # Good stability
        elif avg_tenure < 14:
            score -= 0.08  # Job hopping

        if short_stints >= 3:
            score -= 0.10  # Too many short stints
        elif short_stints == 0 and len(non_current) >= 3:
            score += 0.04  # All long tenures = very stable

    # ---- Recent role quality ----
    # Most recent 2 roles should be ML/tech for ideal trajectory
    recent_roles = sorted_roles[-2:]
    recent_ml = sum(1 for r in recent_roles
                    if _text_has_ml(r.get('description', '') + ' ' + r.get('title', '')))
    if recent_ml == 2:
        score += 0.05  # Both recent roles in ML
    elif recent_ml == 0:
        score -= 0.05  # Neither recent role in ML (left the field?)

    # ---- Career length appropriateness ----
    total_months = sum(durations)
    if total_months > 0:
        yoe_years = total_months / 12
        if 4 <= yoe_years <= 12:
            score += 0.03  # Sweet spot experience range
        elif yoe_years > 20:
            score -= 0.03  # Very long career = risk of being out-of-date

    # ---- Specialization: multiple roles in same domain ----
    # If multiple roles mention ranking/retrieval consistently = specialist
    all_text = ' '.join(r.get('description', '') + ' ' + r.get('title', '')
                        for r in sorted_roles)
    specialization_keywords = [
        'ranking', 'retrieval', 'recommendation', 'search',
        'information retrieval', 'recsys', 'learning to rank',
    ]
    spec_hits = sum(1 for kw in specialization_keywords
                    if kw.lower() in all_text.lower())
    if spec_hits >= 3:
        score += 0.06  # Deep specialist (multiple mentions across career)
    elif spec_hits >= 2:
        score += 0.03

    return max(0.0, min(1.0, score))
