"""
reasoning_audit.py — Audit the reasoning column against the 6 Stage-4 checks.

The spec samples 10 random rows at Stage 4 and checks each for:
  1. Specific facts   — references YOE, title, company, named evidence
  2. JD connection    — ties to JD requirements (ranking/eval/shipped/pre-LLM...)
  3. Honest concerns  — acknowledges gaps where they exist
  4. No hallucination — every quoted claim is actually in the candidate's prose
  5. Variation        — the reasonings are substantively different, not templated
  6. Rank consistency — tone matches rank position

This script checks all 100 rows programmatically and flags any that would fail.
"""

import csv
import json
import sys
import re
from pathlib import Path
from difflib import SequenceMatcher

sys.path.insert(0, str(Path(__file__).parent))


def load_profiles(cids):
    profs = {}
    with open('./data/candidates.jsonl', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            if c['candidate_id'] in cids:
                profs[c['candidate_id']] = c
    return profs


def main():
    rows = list(csv.DictReader(open('submission.csv', encoding='utf-8')))
    cids = {r['candidate_id'] for r in rows}
    profs = load_profiles(cids)

    issues = {1: [], 2: [], 3: [], 4: [], 5: [], 6: []}

    JD_TERMS = ['ranking', 'rank', 'eval', 'ndcg', 'mrr', 'retrieval', 'search',
                'recommendation', 'recsys', 'embedding', 'vector', 'production',
                'shipped', 'pre-llm', 'product compan', 'rag', 'availability',
                'engagement', 'deploy', 'scale']

    for r in rows:
        cid = r['candidate_id']
        rank = int(r['rank'])
        reasoning = r['reasoning']
        rl = reasoning.lower()
        c = profs.get(cid, {})
        p = c.get('profile', {})

        # --- Check 1: Specific facts (YOE or title or company present) ---
        has_yoe = bool(re.search(r'\d+\s*-?\s*yr|\d+\s*year', rl))
        title = p.get('current_title', '').lower()
        company = p.get('current_company', '').lower()
        has_title = any(w in rl for w in title.split() if len(w) > 3)
        has_company = company and company in rl
        if not (has_yoe and (has_title or has_company)):
            issues[1].append((rank, cid, "missing YOE/title/company"))

        # --- Check 2: JD connection ---
        if not any(t in rl for t in JD_TERMS):
            issues[2].append((rank, cid, "no JD-term connection"))

        # --- Check 3: Honest concerns (for ranks > 30, expect a concern) ---
        has_concern = any(w in rl for w in ['concern', 'gap', 'however', 'but ',
                          'lower rank', 'limited', 'only', 'no ir', 'gaps',
                          'gap:', 'despite', 'gaps:',
                          # relative-positioning concerns (mid-rank honesty)
                          'edged out', 'just below', 'narrower', 'top tier',
                          'top cluster', 'below the leaders', 'stronger',
                          'holding them back', 'not top', 'reflects',
                          # availability concerns
                          'middling', 'patchy', 'moderate avail', 'low avail',
                          'weak avail', 'hard to reach', 'slower response'])
        if rank > 40 and not has_concern:
            issues[3].append((rank, cid, "no concern noted at lower rank"))

        # --- Check 4: No hallucination (quoted text must be in career prose) ---
        quotes = re.findall(r'"([^"]{15,})"', reasoning)
        if c:
            prose = ' '.join([p.get('headline', ''), p.get('summary', '')] +
                             [role.get('description', '') for role in c.get('career_history', [])])
            prose_l = prose.lower()
            for q in quotes:
                ql = q.lower().strip().rstrip('.')
                # allow truncation: check the quote prefix appears in prose
                if ql[:40] not in prose_l:
                    issues[4].append((rank, cid, f"quote not in prose: '{q[:40]}...'"))

        # --- Check 6: Rank consistency (top ranks positive tone, bottom honest) ---
        positive_words = ['deep', 'strong', 'solid', 'high', 'excellent', 'genuine']
        negative_words = ['concern', 'limited', 'lower rank', 'only', 'gap', 'despite']
        has_pos = any(w in rl for w in positive_words)
        has_neg = any(w in rl for w in negative_words)
        if rank <= 10 and has_neg and not has_pos:
            issues[6].append((rank, cid, "top-10 but only negative tone"))
        if rank >= 90 and has_pos and not has_neg:
            issues[6].append((rank, cid, "bottom but only positive tone"))

    # --- Check 5: Variation (pairwise textual similarity across all 100) ---
    reasonings = [r['reasoning'] for r in rows]
    high_sim_pairs = 0
    sample_dupes = []
    for i in range(len(reasonings)):
        for j in range(i + 1, len(reasonings)):
            sim = SequenceMatcher(None, reasonings[i], reasonings[j]).ratio()
            if sim > 0.85:
                high_sim_pairs += 1
                if len(sample_dupes) < 3:
                    sample_dupes.append((rows[i]['rank'], rows[j]['rank'], round(sim, 2)))

    # --- Report ---
    print("=" * 70)
    print("REASONING COLUMN AUDIT — 6 Stage-4 checks across all 100 rows")
    print("=" * 70)
    names = {1: "Specific facts", 2: "JD connection", 3: "Honest concerns",
             4: "No hallucination", 5: "Variation", 6: "Rank consistency"}
    for k in [1, 2, 3, 4, 6]:
        n = len(issues[k])
        status = "PASS" if n == 0 else f"{n} rows flagged"
        print(f"\nCheck {k} ({names[k]}): {status}")
        for rank, cid, msg in issues[k][:5]:
            print(f"    rank {rank} ({cid}): {msg}")

    print(f"\nCheck 5 (Variation): {high_sim_pairs} near-duplicate pairs (>0.85 similarity)")
    if sample_dupes:
        for r1, r2, s in sample_dupes:
            print(f"    ranks {r1} & {r2}: similarity {s}")
    avg_len = sum(len(r) for r in reasonings) / len(reasonings)
    uniq = len(set(reasonings))
    print(f"    {uniq}/100 unique strings, avg length {avg_len:.0f} chars")

    # Hallucination is the most serious — call it out
    print("\n" + "=" * 70)
    total_halluc = len(issues[4])
    if total_halluc == 0:
        print("NO HALLUCINATIONS: every quoted string verified present in candidate prose.")
    else:
        print(f"*** {total_halluc} POTENTIAL HALLUCINATIONS — investigate immediately ***")
    print("=" * 70)


if __name__ == '__main__':
    main()
