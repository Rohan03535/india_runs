"""
audit_submission.py — does the full gate stack HURT the actual submission?

Builds a fresh, independent validation batch concentrated where the new gates
(location, authenticity, cross-encoder) could do damage:
  A. candidates in the CURRENT submission top-100 (validate the shortlist itself)
  B. high-LTR candidates the AUTHENTICITY gate penalised (false-positive check:
     are we burying genuine strong people as 'fakes'?)
  C. high-LTR candidates the LOCATION gate penalised (confirm they're really
     abroad / wrong-fit, not collateral damage)
  D. ML-titled India candidates the model ranks 100-1500 (under-ranking check)

Renders readable profiles (no feature/score leak) for blind labelling, then those
labels merge into the gold set and we re-measure. Outputs to eval/gold/.
"""
import argparse, csv, json, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
ARTS = Path('./artifacts'); OUT = Path('./eval/gold'); DATA = './data/candidates.jsonl'
SEED = 29


def load_existing():
    have = {}
    for p in [Path('./eval/gold/labels_gold.json')]:
        if p.exists():
            have.update({k: int(v) for k, v in json.load(open(p)).items()})
    sheet = Path('./human_eval/label_sheet.csv')
    if sheet.exists():
        for r in csv.DictReader(open(sheet, encoding='utf-8')):
            if r.get('your_tier', '').strip():
                have.setdefault(r['candidate_id'], int(r['your_tier']))
    ap = Path('./eval/gold/labels_gold_audit.json')
    if ap.exists():
        have.update({k: int(v) for k, v in json.load(open(ap)).items()})
    return have


def main():
    import random
    rng = random.Random(SEED)
    ci = pickle.load(open(ARTS / 'candidate_ids.pkl', 'rb'))
    feats = pickle.load(open(ARTS / 'features.pkl', 'rb'))
    idx = {c: i for i, c in enumerate(ci)}
    beh = np.load(ARTS / 'behavioral_mults.npy'); hp = np.load(ARTS / 'honeypot_flags.npy')
    X = np.load(ARTS / 'feature_matrix.npy')
    auth = np.load(ARTS / 'authenticity_mult.npy')
    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
    ltr = ensemble_predict(load_ltr_model(str(ARTS / 'ltr_model.json')),
                           load_lgb_model(str(ARTS / 'lgb_model.txt')), X).astype(float)
    ltr_n = (ltr - ltr.min()) / (ltr.max() - ltr.min() + 1e-12)
    loc = np.array([1.0 if feats[i].get('in_india', False) else
                    (0.8 if feats[i].get('willing_to_relocate', False) else 0.5)
                    for i in range(len(ci))])
    full = ltr_n * beh * loc * auth
    full[hp] = -np.inf
    order = np.argsort(full)[::-1]
    rank_of = {ci[order[r]]: r + 1 for r in range(len(order))}

    have = load_existing()
    taken = set(have)
    strata = {}

    def add(cands, name, k):
        pool = [c for c in cands if c not in taken]
        picks = rng.sample(pool, min(k, len(pool))) if len(pool) > k else pool
        for c in picks:
            taken.add(c); strata[c] = name
        return picks

    # A. actual submission top-100
    sub = [r['candidate_id'] for r in csv.DictReader(open('submission.csv', encoding='utf-8'))]
    add(sub, 'submission_top100', 22)
    # B. high-LTR but authenticity-penalised (false-positive check)
    hi_ltr = set(ci[i] for i in np.argsort(ltr_n)[::-1][:3000])
    add([c for c in hi_ltr if auth[idx[c]] < 0.8 and not hp[idx[c]]],
        'authenticity_penalised_highLTR', 12)
    # C. high-LTR but location-penalised
    add([c for c in hi_ltr if loc[idx[c]] < 1.0 and not hp[idx[c]]],
        'location_penalised_highLTR', 8)
    # D. ML-title India, full-gate rank 100-1500 (under-ranking check)
    band = set(ci[order[r]] for r in range(100, 1500))
    ML = ('machine learning', 'ml engineer', 'ai engineer', 'data scientist', 'nlp',
          'applied scientist', 'search engineer', 'ranking', 'recommendation', 'applied ml')
    midcands = []
    with open(DATA, encoding='utf-8') as f:
        for line in f:
            c = json.loads(line)
            cid = c['candidate_id']
            if cid in band and feats[idx[cid]].get('in_india', False):
                t = (c['profile'].get('current_title') or '').lower()
                if any(m in t for m in ML):
                    midcands.append(cid)
    add(midcands, 'underrank_check', 10)

    selected = list(strata); rng.shuffle(selected)
    profs = {}
    with open(DATA, encoding='utf-8') as f:
        for line in f:
            c = json.loads(line)
            if c['candidate_id'] in strata:
                profs[c['candidate_id']] = c

    md = ["# Submission Audit — blind-label these 0-5 vs the JD\n",
          "Score demonstrated work (career prose), discount the self-reported skills.\n---\n"]
    for n, cid in enumerate(selected, 1):
        c = profs[cid]; p = c['profile']; s = c.get('redrob_signals', {})
        md.append(f"\n## {n}. `{cid}`")
        md.append(f"- **Headline:** {p.get('headline','')}")
        md.append(f"- **Current:** {p.get('current_title','')} @ {p.get('current_company','')} "
                  f"({p.get('current_company_size','')}, {p.get('current_industry','')})")
        md.append(f"- **YOE:** {p.get('years_of_experience','')} | "
                  f"**Location:** {p.get('location','')}, {p.get('country','')}")
        if p.get('summary'):
            md.append(f"- **Summary:** {p['summary'][:380]}")
        md.append("\n  **Career history:**")
        for r in c.get('career_history', []):
            md.append(f"  - **{r.get('title','')}** @ {r.get('company','')} "
                      f"({r.get('start_date','')}->{r.get('end_date') or 'present'}, "
                      f"{r.get('duration_months','')}mo)")
            if r.get('description'):
                md.append(f"    > {r['description'][:260]}")
        edu = c.get('education', [])
        if edu:
            md.append("\n  **Education:** " + "; ".join(
                f"{e.get('degree','')} {e.get('field_of_study','')} @ {e.get('institution','')}" for e in edu))
        md.append(f"\n  **Signals:** last_active={s.get('last_active_date','')}, "
                  f"open_to_work={s.get('open_to_work_flag','')}, "
                  f"response_rate={s.get('recruiter_response_rate','')}, "
                  f"notice_days={s.get('notice_period_days','')}, "
                  f"github={s.get('github_activity_score','')}")
        sk = c.get('skills', [])
        if sk:
            md.append("  **Skills (self-reported):** " + ", ".join(
                f"{x.get('name','')}({x.get('proficiency','')[:3]})" for x in sk[:12]))
        md.append("\n  **TIER (0-5): ____**\n---")
    (OUT / 'audit_profiles.md').write_text("\n".join(md), encoding='utf-8')

    meta = {cid: {'stratum': strata[cid], 'model_rank': rank_of.get(cid, 99999),
                  'auth_mult': round(float(auth[idx[cid]]), 2),
                  'loc_mult': round(float(loc[idx[cid]]), 2),
                  'in_submission_top100': cid in set(sub)} for cid in selected}
    json.dump(meta, open(OUT / 'audit_meta.json', 'w'), indent=0)
    from collections import Counter
    print(f"Audit batch: {len(selected)} new candidates")
    for k, v in Counter(strata.values()).most_common():
        print(f"  {k:<32} {v}")
    print(f"Wrote {OUT/'audit_profiles.md'} and {OUT/'audit_meta.json'}")


if __name__ == '__main__':
    main()
