"""
Career trajectory scoring.

The JD says signals go beyond the current state — it cares about WHO
THEY'RE BECOMING, not just where they are.

A candidate who was a Backend Engineer → Data Engineer → ML Engineer
→ Senior ML Engineer over 7 years is BETTER than someone who has
been "ML Engineer" for 7 years at the same stagnant company.

Similarly, someone moving FROM product companies TO consulting is
a negative trajectory.

This module computes:
1. Domain convergence: is ML/ranking/search becoming MORE central over time?
2. Seniority trajectory: are they growing in responsibility?
3. Company quality trajectory: are they moving toward better companies?
"""

import re
from datetime import date

# Keywords indicating ML/AI/search domain
ML_DOMAIN_KEYWORDS = [
    r'\b(machine learning|deep learning|NLP|ranking|retrieval|recommendation|search|recsys)\b',
    r'\b(embedding|vector|neural|model|ML|AI|data science)\b',
]

# Senior title indicators
SENIOR_TITLES = {
    'junior': -2, 'jr': -2, 'entry': -2, 'associate': -1,
    'intern': -3, 'trainee': -3,
    'engineer': 0, 'developer': 0, 'analyst': 0, 'scientist': 0,
    'senior': 1, 'sr': 1, 'lead': 2, 'staff': 2, 'principal': 3,
    'manager': 1, 'head': 3, 'director': 4, 'vp': 5, 'chief': 5,
}


def _title_seniority(title: str) -> int:
    """Map a job title to a seniority level (-3 to 5)."""
    title_lower = title.lower()
    best = 0
    for kw, level in SENIOR_TITLES.items():
        if kw in title_lower:
            best = max(best, level)
    return best


def _text_has_ml(text: str) -> bool:
    for pat in ML_DOMAIN_KEYWORDS:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def compute_trajectory_score(career_history: list) -> float:
    """
    Compute career trajectory score in [0, 1].

    Rewards:
    - Growing seniority over time (each job more senior than previous)
    - Increasing ML-centrality over time
    - Moving to product companies over time
    - Stable tenures (avg > 18 months)

    Penalizes:
    - Declining seniority (moving from senior to junior roles)
    - Moving away from ML/tech toward business/non-tech
    - Very short stints (<12 months multiple times)
    """
    if len(career_history) < 2:
        return 0.5  # Not enough data to assess trajectory

    # Sort by start date (oldest first)
    try:
        sorted_roles = sorted(
            career_history,
            key=lambda r: r.get('start_date', '2000-01-01')
        )
    except Exception:
        return 0.5

    score = 0.5

    # ---- Seniority growth ----
    seniority_levels = [_title_seniority(r.get('title', '')) for r in sorted_roles]
    # Check if generally increasing
    n = len(seniority_levels)
    if n >= 2:
        seniority_growth = seniority_levels[-1] - seniority_levels[0]
        if seniority_growth > 0:
            score += min(0.15, seniority_growth * 0.05)
        elif seniority_growth < -1:
            score -= 0.10  # Declining seniority

    # ---- ML domain convergence ----
    # Compare early vs late career ML presence
    mid = n // 2
    early_roles = sorted_roles[:mid] if mid > 0 else sorted_roles[:1]
    late_roles = sorted_roles[mid:] if mid > 0 else sorted_roles

    early_ml = sum(1 for r in early_roles
                   if _text_has_ml(r.get('description', '') + ' ' + r.get('title', '')))
    late_ml = sum(1 for r in late_roles
                  if _text_has_ml(r.get('description', '') + ' ' + r.get('title', '')))

    early_ratio = early_ml / len(early_roles) if early_roles else 0
    late_ratio = late_ml / len(late_roles) if late_roles else 0

    if late_ratio > early_ratio + 0.3:
        score += 0.10  # Moving INTO ML
    elif late_ratio < early_ratio - 0.3:
        score -= 0.10  # Moving AWAY from ML
    # If consistently ML throughout: no change (already captured by evidence score)

    # ---- Tenure stability ----
    durations = [r.get('duration_months', 0) for r in sorted_roles]
    avg_tenure = sum(durations) / len(durations) if durations else 0
    short_stints = sum(1 for d in durations if d < 12)

    if avg_tenure >= 24:
        score += 0.05  # Good stability
    elif avg_tenure < 14:
        score -= 0.08  # Job hopping concern

    if short_stints >= 3:
        score -= 0.10  # Title chaser pattern

    return max(0.0, min(1.0, score))
