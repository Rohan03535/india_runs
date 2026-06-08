"""Test a precise 'YOE exceeds career span' honeypot check before adding to prod."""
import json
from datetime import date

TODAY = date(2026, 6, 8)


def pd(s):
    try:
        return date.fromisoformat(s)
    except Exception:
        return None


def yoe_impossible(cand):
    """Precise check: claimed YOE far exceeds calendar span since first job.
    Guards against truncation (only fires if <10 roles = full history shown)."""
    p = cand['profile']
    career = cand.get('career_history', [])
    yoe = float(p.get('years_of_experience', 0))
    if yoe < 3 or len(career) >= 10:   # skip juniors and possibly-truncated histories
        return False
    starts = [pd(r.get('start_date')) for r in career]
    starts = [d for d in starts if d]
    if not starts:
        return False
    earliest = min(starts)
    span_years = (TODAY - earliest).days / 365.25
    # Impossible: claim 3+ more years of experience than calendar allows since first job
    return yoe > span_years + 3.0


flagged = []
yoe_vs_span = []
role_counts = []
with open('./data/candidates.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        c = json.loads(line)
        if yoe_impossible(c):
            p = c['profile']
            career = c['career_history']
            starts = [pd(r.get('start_date')) for r in career if pd(r.get('start_date'))]
            span = (TODAY - min(starts)).days / 365.25
            flagged.append(c['candidate_id'])
            yoe_vs_span.append((p.get('years_of_experience'), round(span, 1), len(career)))

print(f"Candidates flagged by precise YOE-exceeds-span check: {len(flagged)}")
print(f"\nSample (claimed_YOE, career_span_yrs, n_roles):")
for cid, (y, s, n) in list(zip(flagged, yoe_vs_span))[:20]:
    print(f"  {cid}: claimed {y}yr, span {s}yr, {n} roles")

# Distribution of claimed YOE among flagged
import statistics
ys = [v[0] for v in yoe_vs_span]
spans = [v[1] for v in yoe_vs_span]
if ys:
    print(f"\nClaimed YOE among flagged: min={min(ys)}, max={max(ys)}, median={statistics.median(ys)}")
    print(f"Career span among flagged: min={min(spans)}, max={max(spans)}, median={statistics.median(spans)}")
    print(f"Max roles among flagged: {max(v[2] for v in yoe_vs_span)} (should be <10)")

# Check the 4 known cases are caught
known = {'CAND_0039754', 'CAND_0010770', 'CAND_0055992', 'CAND_0091534'}
print(f"\nKnown 4 honeypots caught: {known & set(flagged)} ({len(known & set(flagged))}/4)")
