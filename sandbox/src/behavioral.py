"""
Behavioral availability multiplier.

The JD is explicit: "a perfect-on-paper candidate who hasn't logged in for
6 months and has a 5% recruiter response rate is, for hiring purposes, not
actually available. Down-weight them appropriately."

This module computes a multiplier in [0.3, 1.4] applied MULTIPLICATIVELY on
top of the evidence score.  It does NOT add to the score — it gates
availability.
"""

from datetime import date

# Reference date — keep fixed so ranking is reproducible
REFERENCE_DATE = date(2026, 6, 5)

# ML-relevant skill names for assessment score signal
ML_SKILL_KEYWORDS = {
    'machine learning', 'deep learning', 'nlp', 'natural language',
    'information retrieval', 'search', 'ranking', 'recommendation',
    'python', 'pytorch', 'tensorflow', 'xgboost', 'statistics',
    'data science', 'ml', 'ai',
}


def compute_behavioral_multiplier(signals):
    """
    Compute behavioral availability multiplier from redrob_signals dict.
    Returns float in [0.3, 1.4].
    """
    mult = 1.0

    # ---- 1. Recency of platform activity ------------------------------------
    # The single strongest availability signal: have they been active recently?
    last_active_str = signals.get('last_active_date', '')
    try:
        last_active = date.fromisoformat(last_active_str)
        days_ago = (REFERENCE_DATE - last_active).days
        if days_ago <= 7:
            mult *= 1.18      # Active this week
        elif days_ago <= 30:
            mult *= 1.08      # Active this month
        elif days_ago <= 60:
            mult *= 1.0       # Normal
        elif days_ago <= 90:
            mult *= 0.88
        elif days_ago <= 180:
            mult *= 0.72
        elif days_ago <= 365:
            mult *= 0.52
        else:
            mult *= 0.33      # Over a year — effectively unavailable
    except (ValueError, TypeError, AttributeError):
        mult *= 0.75          # Unknown → mild penalty

    # ---- 2. Open to work flag -----------------------------------------------
    if signals.get('open_to_work_flag', False):
        mult *= 1.12
    else:
        mult *= 0.88

    # ---- 3. Recruiter response rate -----------------------------------------
    # Directly measures willingness to engage
    rr = float(signals.get('recruiter_response_rate', 0.3))
    # Map 0→0.45, 0.5→0.73, 1.0→1.0
    mult *= 0.45 + 0.55 * rr

    # ---- 4. Interview completion rate ----------------------------------------
    icr = float(signals.get('interview_completion_rate', 0.5))
    # Map 0→0.80, 0.5→0.90, 1.0→1.05
    mult *= 0.80 + 0.25 * icr

    # ---- 5. Notice period (JD explicitly wants sub-30-day) ------------------
    notice = int(signals.get('notice_period_days', 60))
    if notice == 0:
        mult *= 1.05    # Immediately available
    elif notice <= 15:
        mult *= 1.03
    elif notice <= 30:
        mult *= 1.0     # JD sweet spot
    elif notice <= 60:
        mult *= 0.94
    elif notice <= 90:
        mult *= 0.86
    else:
        mult *= 0.72    # 90+ days is a real hiring friction

    # ---- 6. Verification signals --------------------------------------------
    trust = 0
    if signals.get('verified_email', False):
        trust += 1
    if signals.get('verified_phone', False):
        trust += 1
    if signals.get('linkedin_connected', False):
        trust += 0.5
    mult *= (0.96 + 0.02 * trust)   # 0.96 → 1.01

    # ---- 7. Platform demand signal ------------------------------------------
    # Saved by many recruiters recently = candidate is well-regarded
    saved = min(int(signals.get('saved_by_recruiters_30d', 0)), 25)
    mult *= 1.0 + 0.004 * saved     # up to 1.10 bonus

    # ---- 8. Response speed --------------------------------------------------
    avg_hours = float(signals.get('avg_response_time_hours', 48))
    if avg_hours <= 4:
        mult *= 1.03
    elif avg_hours <= 24:
        mult *= 1.01
    elif avg_hours > 120:
        mult *= 0.96    # Very slow responder

    # ---- 9. Skill assessment scores (platform-verified, not self-reported) ----
    # Candidates who have taken and scored well on ML assessments are more reliable
    assessments = signals.get('skill_assessment_scores', {})
    ml_scores = []
    for skill_name, score in assessments.items():
        skill_lower = skill_name.lower()
        if any(kw in skill_lower for kw in ML_SKILL_KEYWORDS):
            ml_scores.append(float(score))
    if ml_scores:
        avg_ml_score = sum(ml_scores) / len(ml_scores)
        # High assessment scores → slight bonus (max 1.05 at perfect 100)
        mult *= 1.0 + 0.0005 * avg_ml_score   # 0→1.0, 100→1.05

    # ---- 10. GitHub activity (engineering signal) ---------------------------
    github = float(signals.get('github_activity_score', -1))
    if github >= 70:
        mult *= 1.04    # Active open-source contributor
    elif github >= 40:
        mult *= 1.01
    elif github == -1:
        pass            # No GitHub linked — neutral
    elif github < 10:
        mult *= 0.99    # Linked but barely active — very mild penalty

    # ---- 11. Actively job-hunting (applications submitted) ------------------
    # The strongest "actually available" signal: they're applying to jobs NOW.
    # JD wants candidates "we can actually talk to" / "in the job market".
    apps = int(signals.get('applications_submitted_30d', 0))
    if apps >= 5:
        mult *= 1.06    # Actively applying — clearly in the market
    elif apps >= 1:
        mult *= 1.03    # Some recent activity

    # ---- 12. Recruiter demand (profile views) -------------------------------
    # Many recruiters viewing the profile = market validates this candidate
    views = min(int(signals.get('profile_views_received_30d', 0)), 50)
    mult *= 1.0 + 0.001 * views     # up to 1.05 bonus at 50+ views

    return max(0.3, min(1.4, mult))
