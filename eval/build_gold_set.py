"""
build_gold_set.py — Construct an INDEPENDENT gold-evaluation set.

Why this exists
---------------
Every metric in this repo so far (labels_auto, labels_consensus) is derived from
the same hand-engineered features the ranker trains on. Measuring the ranker
against those labels is circular: it tells us how well XGBoost memorises our own
rule, not how well we rank like the JD's author would.

This script breaks the loop. It samples a DIVERSE, ADVERSARIALLY-STRATIFIED set
of candidates and renders them as readable profiles. A labeler (human, or an LLM
acting as a recruiter reading raw prose) then assigns each a tier 0-5 using the
organizers' published rubric — WITHOUT looking at any feature value or model
score. The resulting labels_gold.json is the closest proxy we can build to the
hidden ground truth, and the referee for every architecture decision.

Methodology note (defensible at Stage 4/5)
------------------------------------------
The gold labels are produced by a process that is *methodologically independent*
of the production ranker: it reads the career NARRATIVE (descriptions/summary)
and reasons against the JD's must-haves / nice-to-haves / disqualifiers, and it
explicitly DISCOUNTS the self-reported skills array (the keyword-stuffing trap).
LLM relevance judges are known to over-reward query-term presence
(arxiv 2501.17969, 2602.17170); the rubric here counteracts that by scoring
demonstrated work, not keyword density.

Stratification is built to STRESS the ranker where it was measured to fail:
  - plain-language strong  : shipped real domain work, few JD buzzwords
                             (model was measured to UNDER-rank these)
  - keyword-stuffed traps  : many JD buzzwords, non-tech/services/wrong-domain
                             (model was measured to OVER-rank these)
  - location-mismatch      : strong ML but outside India / no relocation
  - boundary/disagreement  : labeling functions disagree most (hard cases)
  - model top-K            : validate the actual shortlist
  - honeypots              : planted impossible profiles (must be tier 0)
  - random calibration     : anchor the low end

Usage:
    python eval/build_gold_set.py            # default ~90 new candidates
    python eval/build_gold_set.py --n 120
Outputs (in eval/gold/):
    gold_profiles.md   — readable profiles, shuffled, NO feature/score leak
    gold_labels.csv    — stub: candidate_id,tier,rationale  (labeler fills tier)
    gold_meta.json     — hidden: per-candidate stratum + model rank (diagnostics)
"""

import argparse
import csv
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

ARTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'
OUT = Path('./eval/gold')
SEED = 13


def load_existing_labeled():
    """candidate_ids already in the human label_sheet — don't re-sample them
    (we MERGE them into the gold set instead, so prior labeling isn't wasted)."""
    existing = {}
    sheet = Path('./human_eval/label_sheet.csv')
    if sheet.exists():
        for row in csv.DictReader(open(sheet, encoding='utf-8')):
            t = row.get('your_tier', '').strip()
            if t != '':
                existing[row['candidate_id']] = int(t)
    return existing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=90, help='approx number of NEW candidates to sample')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        cand_ids = pickle.load(f)
    with open(ARTS / 'features.pkl', 'rb') as f:
        feats = pickle.load(f)
    X = np.load(ARTS / 'feature_matrix.npy')
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')
    disagreement = np.load(ARTS / 'lf_disagreement.npy') if (ARTS / 'lf_disagreement.npy').exists() \
        else np.zeros(len(cand_ids))

    # Current model ranking (for stratification + hidden diagnostics only)
    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
    xgb = load_ltr_model(str(ARTS / 'ltr_model.json'))
    lgb = load_lgb_model(str(ARTS / 'lgb_model.txt'))
    scores = ensemble_predict(xgb, lgb, X) * beh
    scores = scores.copy()
    scores[hp] = -np.inf
    order = np.argsort(scores)[::-1]
    rank_of = {cand_ids[idx]: pos + 1 for pos, idx in enumerate(order)}
    idx_of = {cid: i for i, cid in enumerate(cand_ids)}

    rng = random.Random(SEED)
    existing = load_existing_labeled()
    taken = set(existing.keys())          # don't re-sample already-labeled
    strata = {}                            # cid -> stratum name

    # The hand-engineered features are SPARSE high-precision flags (shipped_domain
    # fires for only ~69/100K) and are exactly what the ranker is blind to for
    # plain-language candidates. So we stratify the diagnostic strata from RAW
    # profile archetypes (titles / companies / skills array), not features.
    ML_TITLE = ('machine learning', 'ml engineer', 'ai engineer', 'data scientist',
                'nlp', 'applied scientist', 'research scientist', 'search engineer',
                'ranking', 'recommendation', 'applied ml', 'deep learning', 'ai/ml',
                'staff machine', 'principal', 'mle')
    NONTECH_TITLE = ('marketing', 'sales', 'hr ', 'human resource', 'recruit',
                     'accountant', 'finance', 'operations manager', 'graphic',
                     'designer', 'content writer', 'copywriter', 'project manager',
                     'product manager', 'business analyst', 'customer support',
                     'customer success', 'account manager', 'supply chain')
    SERVICES = {'tcs', 'infosys', 'wipro', 'accenture', 'cognizant', 'capgemini',
                'tech mahindra', 'mindtree', 'ltimindtree', 'hcl', 'mphasis',
                'hexaware', 'persistent'}
    ML_SKILL = ('machine learning', 'deep learning', 'nlp', 'tensorflow', 'pytorch',
                'llm', 'rag', 'embeddings', 'vector', 'recommendation', 'ranking',
                'transformers', 'fine-tun', 'semantic search', 'learning to rank')

    raw = {}   # cid -> light dict for archetype stratification
    with open(DATA_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            p = c['profile']
            title = (p.get('current_title') or '').lower()
            ml_skills = sum(1 for sk in c.get('skills', [])
                            if any(m in (sk.get('name', '') or '').lower() for m in ML_SKILL))
            raw[c['candidate_id']] = {
                'title': title,
                'country': (p.get('country') or '').lower(),
                'company': (p.get('current_company') or '').lower(),
                'ml_skills': ml_skills,
                'is_ml_title': any(t in title for t in ML_TITLE),
                'is_nontech_title': any(t in title for t in NONTECH_TITLE),
            }

    def add(cands, name, k):
        pool = [c for c in cands if c not in taken]
        picks = rng.sample(pool, min(k, len(pool))) if len(pool) > k else pool
        for c in picks:
            taken.add(c)
            strata[c] = name
        return len(picks)

    def band(lo, hi):
        return [cand_ids[order[i]] for i in range(lo, min(hi, len(order)))]

    in_india = {cid: bool(feats[idx_of[cid]].get('in_india', False)) for cid in cand_ids}

    # ---- S1: model top of shortlist (validate the picks we'd actually submit)
    add(band(0, 30), 'model_top_1_30', 10)
    # ---- S2: model 31-100 (the UNDER-RANKING zone — plain-language tier-5s hide here)
    add(band(30, 100), 'model_31_100', 10)

    # ---- S3: under-ranking probe — ML-titled, India, NOT a services co, but the
    #          model ranks them mediocre (100-4000). Plain-language tier-5s hide here.
    mid = set(band(100, 4000))
    plain = [c for c in mid
             if raw[c]['is_ml_title'] and in_india[c]
             and not any(s in raw[c]['company'] for s in SERVICES)
             and not hp[idx_of[c]]]
    add(plain, 'underrank_probe_ml_india', 16)

    # ---- S4: keyword-stuffed traps — non-tech title BUT many ML skills self-reported
    traps = [c for c in cand_ids
             if raw[c]['is_nontech_title'] and raw[c]['ml_skills'] >= 4
             and not hp[idx_of[c]]]
    traps.sort(key=lambda c: -raw[c]['ml_skills'])  # most stuffed first
    add(traps, 'keyword_stuffed_trap', 14)

    # ---- S5: location-mismatch strong — ML-titled but outside India
    loc = [c for c in cand_ids
           if raw[c]['is_ml_title'] and not in_india[c] and not hp[idx_of[c]]]
    add(loc, 'location_mismatch', 8)

    # ---- S6: boundary / high labeling-function disagreement (hardest calls)
    bnd = [cand_ids[i] for i in np.argsort(disagreement)[::-1][:3000] if not hp[i]]
    add(bnd, 'boundary_disagreement', 10)

    # ---- S7: honeypots (must be tier 0 — attention check)
    add([cand_ids[i] for i in range(len(cand_ids)) if hp[i]], 'honeypot', 6)

    # ---- S8: random calibration across the whole pool
    add(list(cand_ids), 'random_calibration', max(0, args.n - len(strata)))

    selected = list(strata.keys())
    rng.shuffle(selected)

    # Load full profiles
    profiles = {}
    with open(DATA_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            if c['candidate_id'] in selected:
                profiles[c['candidate_id']] = c

    # ---- Render readable profiles (NO feature values, NO model score) ----
    md = ["# Gold Evaluation Set — label each candidate 0-5 against the JD\n",
          "Read the CAREER NARRATIVE against docs/job_description.txt. "
          "Score demonstrated work, NOT the self-reported skills list.\n",
          "Rubric (organizers'): **5** perfect fit (shipped ranking/search/recsys at a "
          "product co, eval-framework, pre-LLM ML, 5-9yr, available, India/relocate); "
          "**4** strong, one soft gap; **3** relevant but missing a must-have; "
          "**2** adjacent (tech but wrong domain / services-only); **1** weak "
          "(tech, no ML / very junior); **0** disqualified (non-tech, services-only "
          "whole career, impossible/honeypot, CV/speech-only, pure research, "
          "stopped coding 18mo+).\n",
          "JD disqualifiers to apply hard: pure-research-no-production; <12mo "
          "LangChain-only AI with no pre-LLM ML; senior who stopped coding; "
          "career-only at TCS/Infosys/Wipro/etc; CV/speech/robotics primary; "
          "5+yr closed-source no external validation.\n",
          "Behavioral: down-weight not-open-to-work + low response rate + long inactivity.\n",
          "---\n"]

    for n, cid in enumerate(selected, 1):
        c = profiles[cid]
        p = c['profile']
        s = c.get('redrob_signals', {})
        md.append(f"\n## {n}. `{cid}`")
        md.append(f"- **Headline:** {p.get('headline','')}")
        md.append(f"- **Current:** {p.get('current_title','')} @ {p.get('current_company','')} "
                  f"({p.get('current_company_size','')}, {p.get('current_industry','')})")
        md.append(f"- **YOE:** {p.get('years_of_experience','')}  |  "
                  f"**Location:** {p.get('location','')}, {p.get('country','')}")
        if p.get('summary'):
            md.append(f"- **Summary:** {p['summary'][:380]}")
        md.append("\n  **Career history:**")
        for r in c.get('career_history', []):
            md.append(f"  - **{r.get('title','')}** @ {r.get('company','')} "
                      f"({r.get('start_date','')}→{r.get('end_date') or 'present'}, "
                      f"{r.get('duration_months','')}mo)")
            if r.get('description'):
                md.append(f"    > {r['description'][:280]}")
        edu = c.get('education', [])
        if edu:
            md.append("\n  **Education:** " + "; ".join(
                f"{e.get('degree','')} {e.get('field_of_study','')} @ {e.get('institution','')}"
                f" [{e.get('tier','')}]" for e in edu))
        md.append(f"\n  **Signals:** last_active={s.get('last_active_date','')}, "
                  f"open_to_work={s.get('open_to_work_flag','')}, "
                  f"response_rate={s.get('recruiter_response_rate','')}, "
                  f"notice_days={s.get('notice_period_days','')}, "
                  f"applications_30d={s.get('applications_submitted_30d','')}")
        skills = c.get('skills', [])
        if skills:
            md.append("  **Skills (SELF-REPORTED — discount these, beware stuffing):** "
                      + ", ".join(f"{sk.get('name','')}({sk.get('proficiency','')[:3]})"
                                  for sk in skills[:12]))
        md.append("\n  **TIER (0-5): ____**")
        md.append("---")

    (OUT / 'gold_profiles.md').write_text("\n".join(md), encoding='utf-8')

    # ---- Stub label sheet (pre-seed with existing human labels so they're kept) ----
    with open(OUT / 'gold_labels.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['candidate_id', 'tier', 'rationale'])
        for cid in selected:
            w.writerow([cid, '', ''])

    # ---- Hidden meta (stratum + model rank) for diagnostics AFTER labeling ----
    meta = {cid: {'stratum': strata[cid],
                  'model_rank': rank_of.get(cid, 99999),
                  'is_honeypot': bool(hp[idx_of[cid]])}
            for cid in selected}
    with open(OUT / 'gold_meta.json', 'w') as f:
        json.dump(meta, f, indent=2)

    from collections import Counter
    print(f"Gold set: {len(selected)} NEW candidates "
          f"(+{len(existing)} already human-labeled = {len(selected)+len(existing)} total)")
    print("Stratum distribution:")
    for k, v in Counter(strata.values()).most_common():
        print(f"  {k:<26} {v}")
    print(f"\nWrote:\n  {OUT/'gold_profiles.md'}  <- read & label\n"
          f"  {OUT/'gold_labels.csv'}   <- fill tier (0-5) + rationale\n"
          f"  {OUT/'gold_meta.json'}    <- hidden strata/ranks (diagnostics)")


if __name__ == '__main__':
    main()
