"""
Honeypot / impossible-profile detector.

The spec states ~80 honeypot candidates with subtly impossible profiles.
These must NOT appear in the top 100 (>10% honeypots in top 100 = disqualification).

Strategy: high-precision detection with carefully validated checks.
False positives (penalizing real candidates) hurt NDCG more than
false negatives (missing some planted honeypots).

v2 (post-audit): added Check 9 — "claimed YOE exceeds calendar span." A manual
audit (honeypot_audit.py) found ~25 honeypots claiming 11-17 yrs experience while
their continuous career timeline only supports 1-8 yrs (the canonical honeypot:
"8 years experience at a company founded 3 years ago"). FOUR of these were in the
top-100, including the #1 pick. The original 8 checks compared durations to YOE
but never compared YOE to the CALENDAR SPAN since the first job — this closes that gap.
"""

from datetime import date

# Fixed reference date for reproducibility (matches behavioral.py)
REFERENCE_DATE = date(2026, 6, 8)


def detect_honeypot(candidate) -> bool:
    """
    Return True if the profile appears to be impossible/fabricated.
    Any single hit forces the candidate to the bottom of the ranking.
    """
    profile = candidate['profile']
    career = candidate.get('career_history', [])
    skills = candidate.get('skills', [])
    education = candidate.get('education', [])

    claimed_yoe = float(profile.get('years_of_experience', 0))
    claimed_months = claimed_yoe * 12

    # ---- Check 1: YOE vs sum of role durations ----------------------------
    total_role_months = sum(r.get('duration_months', 0) for r in career)
    if claimed_months > 12:
        # Sum of roles claims more than 1.6× the stated YOE
        if total_role_months > claimed_months * 1.6:
            return True
        # Sum of roles is less than 35% of stated YOE (huge gap)
        if total_role_months < claimed_months * 0.35 and len(career) >= 2:
            return True

    # ---- Check 2: Any single role longer than total stated YOE -------------
    for role in career:
        dur = role.get('duration_months', 0)
        if claimed_months > 6 and dur > claimed_months * 1.3:
            return True

    # ---- Check 3: Multiple impossible advanced/expert skills with 0 months --
    zero_dur_expert = sum(
        1 for s in skills
        if s.get('proficiency') in ('expert', 'advanced')
        and s.get('duration_months', 0) == 0
    )
    if zero_dur_expert >= 4:
        return True

    # ---- Check 4: Date-level inconsistencies --------------------------------
    for role in career:
        start_str = role.get('start_date')
        end_str = role.get('end_date')
        if not start_str:
            continue
        try:
            start = date.fromisoformat(start_str)
            if end_str:
                end = date.fromisoformat(end_str)
                if end < start:
                    return True  # End before start
                reported = role.get('duration_months', 0)
                actual = (end.year - start.year) * 12 + (end.month - start.month)
                if reported > 0 and abs(actual - reported) > 8:
                    return True  # Duration mismatch by 8+ months
        except (ValueError, TypeError):
            pass

    # ---- Check 5: is_current=True but end_date is set ----------------------
    for role in career:
        if role.get('is_current', False) and role.get('end_date') is not None:
            return True

    # ---- Check 6: Multiple simultaneously current roles --------------------
    n_current = sum(1 for r in career if r.get('is_current', False))
    if n_current > 1:
        return True

    # ---- Check 7: Education end before start --------------------------------
    for edu in education:
        if edu.get('end_year', 9999) < edu.get('start_year', 0):
            return True

    # ---- Check 8: Future start dates (started after today) -----------------
    today = date.today()
    for role in career:
        start_str = role.get('start_date', '')
        try:
            if date.fromisoformat(start_str) > today:
                return True
        except (ValueError, TypeError):
            pass

    # ---- Check 9: Claimed YOE far exceeds calendar span since first job ------
    # The canonical honeypot ("8 yrs experience at a company founded 3 yrs ago"):
    # claiming far more years of experience than the time elapsed since the
    # first job. Guard against truncated histories: only fire when <10 roles
    # (schema max is 10, so <10 means the full career is shown). 3-year buffer
    # absorbs gaps/rounding. Validated: catches 25 candidates claiming 11-17 yrs
    # with 1-8 yr spans; flags zero legitimate seniors (whose span ≈ their YOE).
    if claimed_yoe >= 3 and len(career) < 10:
        role_starts = []
        for role in career:
            sd = role.get('start_date')
            try:
                role_starts.append(date.fromisoformat(sd))
            except (ValueError, TypeError):
                pass
        if role_starts:
            earliest = min(role_starts)
            span_years = (REFERENCE_DATE - earliest).days / 365.25
            if claimed_yoe > span_years + 3.0:
                return True

    return False
