"""
trap_tests.py — Verify the system handles the dataset's KNOWN traps.

The spec/JD explicitly describe the traps the organizers built in. These are
the closest thing to external ground truth we have. We test against THEIR stated
design, not our own labels:

  TRAP 1 (keyword stuffer): non-tech career (e.g. Marketing Manager) with AI
          keywords stuffed in the skills array. JD: "a candidate who has all the
          AI keywords but whose title is Marketing Manager is not a fit." MUST rank low.

  TRAP 2 (plain-language Tier-5): built a recsys/ranking system at a product
          company but never uses buzzwords like "RAG"/"Pinecone". JD says these
          ARE fits. CAND_0000031 (Swiggy RecSys) is the canonical example. MUST
          survive recall and land near the top.

  TRAP 3 (behavioral down-weight): perfect-on-paper but inactive/unresponsive
          candidates must be pushed down by the behavioral multiplier.
"""

import json
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Load submission ranks
ranks = {}
with open('./submission.csv', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        ranks[row['candidate_id']] = int(row['rank'])


def load_candidate(cid):
    with open('./data/candidates.jsonl', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            if c['candidate_id'] == cid:
                return c
    return None


# Find total ranking position for candidates NOT in top-100
from src.features import extract_features
from src.honeypot import detect_honeypot
from src.behavioral import compute_behavioral_multiplier
from src.scorer import compute_evidence_score
import numpy as np
import pickle

ARTS = Path('./artifacts')
with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
    cand_ids = pickle.load(f)
id_to_idx = {c: i for i, c in enumerate(cand_ids)}

# Recompute full ranking to get positions beyond top-100
X = np.load(ARTS / 'feature_matrix.npy')
beh = np.load(ARTS / 'behavioral_mults.npy')
hp = np.load(ARTS / 'honeypot_flags.npy')
from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
xgb = load_ltr_model(str(ARTS / 'ltr_model.json'))
lgb = load_lgb_model(str(ARTS / 'lgb_model.txt'))
scores = ensemble_predict(xgb, lgb, X) * beh
scores[hp] = -np.inf
full_order = np.argsort(scores)[::-1]
rank_of = {cand_ids[idx]: pos + 1 for pos, idx in enumerate(full_order)}


print("=" * 70)
print("TRAP 2: Plain-language Tier-5 (CAND_0000031, Swiggy RecSys)")
print("=" * 70)
c = load_candidate('CAND_0000031')
if c:
    p = c['profile']
    print(f"  Title: {p.get('current_title')} @ {p.get('current_company')}")
    print(f"  YOE: {p.get('years_of_experience')}")
    feats = extract_features(c)
    print(f"  domain_count={feats.get('domain_count')}, shipped={feats.get('shipped_domain')}, "
          f"eval={feats.get('has_eval_fw')}, ranking_depth={feats.get('ranking_depth')}")
    print(f"  Uses buzzword 'RAG'/'Pinecone'? "
          f"{'RAG' in feats.get('career_prose','') or 'Pinecone' in feats.get('career_prose','')}")
    print(f"  >>> FULL-POOL RANK: #{rank_of.get('CAND_0000031', 'NOT RANKED')}")
    print(f"  >>> Survives role-gate & honeypot: {'YES' if not detect_honeypot(c) else 'NO (FLAGGED!)'}")
    verdict = "PASS" if rank_of.get('CAND_0000031', 99999) <= 30 else "CONCERN"
    print(f"  >>> Verdict: {verdict} (want top-30, ideally top-10)")


print("\n" + "=" * 70)
print("TRAP 1: Keyword stuffers (non-tech title + AI skills array)")
print("=" * 70)
# Find candidates whose skills array is full of ML keywords but title is non-tech
ML_SKILLS = {'machine learning', 'deep learning', 'nlp', 'tensorflow', 'pytorch',
             'computer vision', 'data science', 'ai', 'neural networks', 'llm'}
NONTECH = {'marketing', 'sales', 'hr', 'human resources', 'accountant', 'recruiter',
           'operations', 'content', 'graphic', 'civil', 'mechanical'}
stuffers = []
with open('./data/candidates.jsonl', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        c = json.loads(line)
        title = c['profile'].get('current_title', '').lower()
        if not any(nt in title for nt in NONTECH):
            continue
        skills = [s.get('name', '').lower() for s in c.get('skills', [])]
        ml_skill_count = sum(1 for s in skills if any(m in s for m in ML_SKILLS))
        if ml_skill_count >= 3:
            stuffers.append((c['candidate_id'], title, ml_skill_count,
                             rank_of.get(c['candidate_id'], 99999)))

stuffers.sort(key=lambda x: x[3])  # by rank (best first)
print(f"  Found {len(stuffers)} keyword-stuffers (non-tech title + 3+ ML skills)")
print(f"  Their ranking positions (lower rank = WORSE, which is what we want):")
for cid, title, n, rk in stuffers[:8]:
    status = "GOOD (buried)" if rk > 1000 else ("OK" if rk > 100 else "*** IN TOP 100! ***")
    print(f"    {cid}: '{title}' ({n} ML skills) -> rank #{rk:,}  {status}")
best_stuffer_rank = min((s[3] for s in stuffers), default=99999)
print(f"  >>> Best-ranked stuffer: #{best_stuffer_rank:,}")
print(f"  >>> Verdict: {'PASS' if best_stuffer_rank > 100 else 'FAIL — stuffer in top 100'}")


print("\n" + "=" * 70)
print("TRAP 3: Behavioral down-weighting (perfect-paper but inactive)")
print("=" * 70)
# Find candidates with high evidence but low behavioral, check they're pushed down
ev = np.load(ARTS / 'evidence_scores.npy')
high_ev_low_beh = []
for i, cid in enumerate(cand_ids):
    if ev[i] > 0.5 and beh[i] < 0.6 and not hp[i]:
        high_ev_low_beh.append((cid, round(float(ev[i]), 2), round(float(beh[i]), 2),
                                rank_of.get(cid, 99999)))
high_ev_low_beh.sort(key=lambda x: -x[1])
print(f"  Found {len(high_ev_low_beh)} high-evidence (>0.5) but low-availability (<0.6) candidates")
for cid, e, b, rk in high_ev_low_beh[:6]:
    print(f"    {cid}: evidence={e}, behavioral={b} -> rank #{rk:,}")
print("  >>> These should be pushed DOWN by the behavioral gate despite strong evidence")
