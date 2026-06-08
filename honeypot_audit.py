"""
honeypot_audit.py — Reconcile detected (39) vs stated (~80) honeypots.

The spec says ~80 honeypots exist with "subtly impossible profiles." Our
production detector (src/honeypot.py, 8 checks) flags 39. If there are ~80 and
we catch ~half, the undetected ones could be sitting in our top-100 — and
honeypot-rate >10% in top-100 is a BINARY Stage-3 disqualification.

This script:
  1. Runs a COMPREHENSIVE set of internal-consistency checks, each tallied
     separately (so we see which impossibility types exist and how many).
  2. Reports the union of high-confidence impossibilities.
  3. Compares against the production detector.
  4. Checks whether ANY flagged-impossible candidate is in the current top-100.

Every check here is a LOGICAL impossibility (not a heuristic), so false
positives should be ~0. We only escalate checks that flag genuine contradictions.
"""

import json
import sys
import csv
from pathlib import Path
from datetime import date
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).parent))

DATA_FILE = './data/candidates.jsonl'
TODAY = date(2026, 6, 8)


def parse_date(s):
    try:
        return date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def audit_candidate(cand):
    """Return a set of impossibility-check names this candidate violates."""
    hits = set()
    profile = cand['profile']
    career = cand.get('career_history', [])
    skills = cand.get('skills', [])
    education = cand.get('education', [])

    yoe = float(profile.get('years_of_experience', 0))
    claimed_months = yoe * 12

    total_role_months = sum(r.get('duration_months', 0) for r in career)

    # --- A: sum of role durations vastly exceeds claimed YOE ---
    if claimed_months > 12 and total_role_months > claimed_months * 1.6:
        hits.add('A_roles_exceed_yoe')
    # --- B: sum of role durations far below claimed YOE ---
    if claimed_months > 12 and total_role_months < claimed_months * 0.35 and len(career) >= 2:
        hits.add('B_roles_below_yoe')

    # --- C: single role longer than claimed total career ---
    for r in career:
        if claimed_months > 6 and r.get('duration_months', 0) > claimed_months * 1.3:
            hits.add('C_single_role_exceeds_yoe')

    # --- D: expert/advanced skills with 0 months used (count >=4) ---
    zero_expert = sum(1 for s in skills
                      if s.get('proficiency') in ('expert', 'advanced')
                      and s.get('duration_months', 0) == 0)
    if zero_expert >= 4:
        hits.add('D_expert_skills_zero_months')

    # --- E: role end_date before start_date ---
    for r in career:
        sd, ed = parse_date(r.get('start_date')), parse_date(r.get('end_date'))
        if sd and ed and ed < sd:
            hits.add('E_role_end_before_start')

    # --- F: duration_months mismatches the date span by >8 months ---
    for r in career:
        sd, ed = parse_date(r.get('start_date')), parse_date(r.get('end_date'))
        if sd and ed:
            actual = (ed.year - sd.year) * 12 + (ed.month - sd.month)
            reported = r.get('duration_months', 0)
            if reported > 0 and abs(actual - reported) > 8:
                hits.add('F_duration_date_mismatch')

    # --- G: is_current True but end_date set ---
    for r in career:
        if r.get('is_current', False) and r.get('end_date') is not None:
            hits.add('G_current_with_enddate')

    # --- H: is_current False but end_date null ---
    for r in career:
        if not r.get('is_current', False) and r.get('end_date') is None:
            hits.add('H_notcurrent_no_enddate')

    # --- I: multiple simultaneously current roles ---
    if sum(1 for r in career if r.get('is_current', False)) > 1:
        hits.add('I_multiple_current')

    # --- J: education end_year < start_year ---
    for e in education:
        if e.get('end_year', 9999) < e.get('start_year', 0):
            hits.add('J_edu_end_before_start')

    # --- K: future role start date ---
    for r in career:
        sd = parse_date(r.get('start_date'))
        if sd and sd > TODAY:
            hits.add('K_future_start')

    # --- L: role end date in the future (beyond today, not just current) ---
    for r in career:
        ed = parse_date(r.get('end_date'))
        if ed and ed > TODAY:
            hits.add('L_future_end')

    # --- M: skill used longer than entire career (duration > claimed YOE) ---
    for s in skills:
        sdur = s.get('duration_months', 0)
        if sdur > 0 and claimed_months > 0 and sdur > claimed_months * 1.5:
            hits.add('M_skill_exceeds_career')

    # --- N: role duration longer than time since it started (impossible) ---
    for r in career:
        sd = parse_date(r.get('start_date'))
        if sd:
            months_since_start = (TODAY.year - sd.year) * 12 + (TODAY.month - sd.month)
            if r.get('duration_months', 0) > months_since_start + 2:
                hits.add('N_duration_exceeds_elapsed')

    # --- O: started working before finishing earliest plausible schooling ---
    # earliest career start vs earliest education start: working 2+ yrs before
    # any education even STARTED is suspicious (you'd be a child)
    earliest_work = None
    for r in career:
        sd = parse_date(r.get('start_date'))
        if sd and (earliest_work is None or sd < earliest_work):
            earliest_work = sd
    earliest_edu_start = min((e.get('start_year', 9999) for e in education), default=None)
    if earliest_work and earliest_edu_start and earliest_edu_start < 9999:
        # working before education started by 1+ years
        if earliest_work.year < earliest_edu_start - 1:
            hits.add('O_work_before_education')

    # --- P: career span vs YOE — career timeline shorter than claimed YOE ---
    starts = [parse_date(r.get('start_date')) for r in career]
    starts = [d for d in starts if d]
    if starts and claimed_months > 12:
        earliest = min(starts)
        span_months = (TODAY.year - earliest.year) * 12 + (TODAY.month - earliest.month)
        # Claimed 2x+ more experience than the calendar allows since first job
        if claimed_months > span_months * 2.0 and span_months > 0:
            hits.add('P_yoe_exceeds_career_span')

    # --- Q: overlapping concurrent roles (3+ at once) ---
    intervals = []
    for r in career:
        sd, ed = parse_date(r.get('start_date')), parse_date(r.get('end_date'))
        if sd:
            intervals.append((sd, ed or TODAY))
    overlap_max = 0
    for i, (s1, e1) in enumerate(intervals):
        concurrent = sum(1 for (s2, e2) in intervals if not (e1 < s2 or s1 > e2))
        overlap_max = max(overlap_max, concurrent)
    if overlap_max >= 3:
        hits.add('Q_triple_concurrent_roles')

    return hits


def main():
    print("Loading production honeypot detector...")
    from src.honeypot import detect_honeypot

    print("Scanning 100,000 candidates for ALL impossibility types...\n")
    check_counts = Counter()
    union_flagged = set()          # any high-confidence impossibility
    production_flagged = set()
    per_candidate_hits = {}

    n = 0
    with open(DATA_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cand = json.loads(line)
            cid = cand['candidate_id']
            n += 1

            hits = audit_candidate(cand)
            if hits:
                union_flagged.add(cid)
                per_candidate_hits[cid] = hits
                for h in hits:
                    check_counts[h] += 1

            if detect_honeypot(cand):
                production_flagged.add(cid)

    print(f"Scanned {n:,} candidates.\n")
    print("Impossibility checks — candidates flagged per check:")
    print("-" * 60)
    for check, count in sorted(check_counts.items(), key=lambda x: -x[1]):
        print(f"  {check:<32} {count:>6,}")

    print("\n" + "=" * 60)
    print(f"Union (ANY impossibility check):     {len(union_flagged):>6,}")
    print(f"Production detector (8 checks):      {len(production_flagged):>6,}")
    print(f"In union but NOT in production:      {len(union_flagged - production_flagged):>6,}")
    print(f"In production but NOT in union:      {len(production_flagged - union_flagged):>6,}")

    # Which checks catch the "extra" ones production misses?
    missed = union_flagged - production_flagged
    if missed:
        missed_checks = Counter()
        for cid in missed:
            for h in per_candidate_hits[cid]:
                missed_checks[h] += 1
        print("\nChecks that catch candidates the production detector MISSES:")
        for check, count in sorted(missed_checks.items(), key=lambda x: -x[1]):
            print(f"  {check:<32} {count:>6,}")

    # ---- Critical: any flagged-impossible candidate in current top-100? ----
    sub_path = Path('./submission.csv')
    if sub_path.exists():
        with open(sub_path, encoding='utf-8') as f:
            top100 = [row['candidate_id'] for row in csv.DictReader(f)]
        in_top = [c for c in top100 if c in union_flagged]
        prod_in_top = [c for c in top100 if c in production_flagged]
        print("\n" + "=" * 60)
        print("TOP-100 HONEYPOT CHECK (the binary DQ risk)")
        print(f"  Comprehensive-flagged honeypots in top-100: {len(in_top)}")
        print(f"  Production-flagged honeypots in top-100:     {len(prod_in_top)}")
        if in_top:
            print(f"  *** RISK: {in_top} ***")
            for c in in_top:
                print(f"      {c}: {per_candidate_hits[c]}")
        else:
            print("  CLEAN: no impossibility-flagged candidate in top-100.")

    # Save the comprehensive honeypot set for use as a stronger detector
    import numpy as np
    out = {
        'union_flagged': sorted(union_flagged),
        'production_flagged': sorted(production_flagged),
        'check_counts': dict(check_counts),
    }
    with open('./eval/honeypot_audit.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("\nSaved eval/honeypot_audit.json")


if __name__ == '__main__':
    main()
