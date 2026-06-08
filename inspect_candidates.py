"""Inspect specific candidates in full detail to judge honeypot vs legit."""
import json
import sys
from datetime import date

TODAY = date(2026, 6, 8)
TARGETS = set(sys.argv[1:]) if len(sys.argv) > 1 else {
    'CAND_0039754', 'CAND_0010770', 'CAND_0055992', 'CAND_0091534'
}


def pd(s):
    try:
        return date.fromisoformat(s)
    except Exception:
        return None


with open('./data/candidates.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        c = json.loads(line)
        if c['candidate_id'] not in TARGETS:
            continue
        p = c['profile']
        print("=" * 72)
        print(f"{c['candidate_id']}  |  YOE claimed: {p.get('years_of_experience')}")
        print(f"  Title: {p.get('current_title')} @ {p.get('current_company')}")
        career = c.get('career_history', [])
        starts = [pd(r.get('start_date')) for r in career if pd(r.get('start_date'))]
        if starts:
            earliest = min(starts)
            span = (TODAY.year - earliest.year) + (TODAY.month - earliest.month) / 12
            print(f"  Earliest job start: {earliest}  ->  calendar span: {span:.1f} yrs")
        total_dur = sum(r.get('duration_months', 0) for r in career) / 12
        print(f"  Sum of role durations: {total_dur:.1f} yrs | # roles: {len(career)}")
        print(f"  Career timeline:")
        for r in sorted(career, key=lambda x: x.get('start_date', '')):
            print(f"    {r.get('start_date')} -> {r.get('end_date')}  "
                  f"({r.get('duration_months')}mo, current={r.get('is_current')})  "
                  f"{r.get('title')} @ {r.get('company')}")
        # Skills sanity
        skills = c.get('skills', [])
        long_skills = [(s['name'], s.get('duration_months', 0)) for s in skills
                       if s.get('duration_months', 0) > p.get('years_of_experience', 0) * 12]
        if long_skills:
            print(f"  Skills used longer than career: {long_skills[:5]}")
        print()
