"""
human_eval_harness.py — Generate a BLIND hand-labeling packet to break the
circular-evaluation loop.

This is the keystone validation. Every metric so far measures the model against
its own auto-labels. This generates a packet where YOU (a human) rank ~40
candidates against the JD WITHOUT seeing the model's opinion, then a companion
script computes rank correlation. If the model and careful human judgment agree,
we submit with real confidence. If they diverge, that's the most valuable thing
we can learn before spending a submission.

Outputs (in human_eval/):
  profiles_to_label.md   — 40 candidate profiles, SHUFFLED, no model scores.
                           You read each against the JD and write a tier 0-5.
  label_sheet.csv        — blank sheet: candidate_id, your_tier  (you fill this)
  model_opinion.json     — HIDDEN model ranks (don't open until you've labeled)

Stratified so the sample spans the full quality range (so correlation is
meaningful), plus planted honeypots & keyword-stuffers as attention checks.

Usage:
    python human_eval_harness.py
    # then: open human_eval/profiles_to_label.md, fill human_eval/label_sheet.csv
    # then: python human_eval/score_agreement.py
"""

import json
import csv
import random
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ARTS = Path('./artifacts')
OUT = Path('./human_eval')
OUT.mkdir(exist_ok=True)
SEED = 7


def main():
    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        cand_ids = pickle.load(f)
    X = np.load(ARTS / 'feature_matrix.npy')
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')

    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
    xgb = load_ltr_model(str(ARTS / 'ltr_model.json'))
    lgb = load_lgb_model(str(ARTS / 'lgb_model.txt'))
    scores = ensemble_predict(xgb, lgb, X) * beh
    scores[hp] = -np.inf
    order = np.argsort(scores)[::-1]
    rank_of = {cand_ids[idx]: pos + 1 for pos, idx in enumerate(order)}

    rng = random.Random(SEED)

    # Stratified sample across model-rank bands
    def sample_band(lo, hi, k):
        band = [cand_ids[order[i]] for i in range(lo, min(hi, len(order)))]
        return rng.sample(band, min(k, len(band)))

    selected = []
    selected += sample_band(0, 10, 7)        # model top-10
    selected += sample_band(10, 40, 8)       # model 11-40
    selected += sample_band(40, 100, 7)      # model 41-100 (incl CAND_0000031 region)
    selected += sample_band(100, 1000, 8)    # model 101-1000
    selected += sample_band(1000, 20000, 6)  # model says mediocre/weak

    # Force-include the canonical plain-language Tier-5 if not already in
    if 'CAND_0000031' not in selected:
        selected.append('CAND_0000031')

    # Planted attention checks: 2 honeypots + 2 keyword stuffers
    honeypot_ids = [cand_ids[i] for i in range(len(cand_ids)) if hp[i]]
    selected += rng.sample(honeypot_ids, min(2, len(honeypot_ids)))

    # Find 2 keyword stuffers (non-tech title + ML skills)
    NONTECH = {'marketing', 'sales', 'hr ', 'accountant', 'operations manager', 'graphic'}
    stuffers = []
    with open('./data/candidates.jsonl', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            t = c['profile'].get('current_title', '').lower()
            if any(nt in t for nt in NONTECH):
                skills = [s.get('name', '').lower() for s in c.get('skills', [])]
                if sum(1 for s in skills if any(m in s for m in
                       ['machine learning', 'deep learning', 'nlp', 'tensorflow', 'ai'])) >= 3:
                    stuffers.append(c['candidate_id'])
            if len(stuffers) >= 50:
                break
    selected += rng.sample(stuffers, min(2, len(stuffers)))

    # Dedup, shuffle for blind presentation
    selected = list(dict.fromkeys(selected))
    rng.shuffle(selected)

    # Load full profiles for the selected
    profiles = {}
    with open('./data/candidates.jsonl', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            if c['candidate_id'] in selected:
                profiles[c['candidate_id']] = c

    # ---- Write the blind labeling packet ----
    md = []
    md.append("# Blind Candidate Labeling — rank these against the JD\n")
    md.append("**Instructions:** For each candidate, read their career history against the "
              "Senior AI Engineer JD (docs/job_description.txt). Assign a tier 0-5:\n")
    md.append("- **5** = Perfect fit: shipped ranking/search/recsys at a product company, "
              "eval-framework experience, pre-LLM ML, 5-9yr, available\n")
    md.append("- **4** = Strong, one soft gap\n")
    md.append("- **3** = Relevant: ML/IR at product co, missing a must-have\n")
    md.append("- **2** = Adjacent: tech but wrong domain, or services company\n")
    md.append("- **1** = Weak: tech but no ML / very junior\n")
    md.append("- **0** = Disqualified: non-tech, services-only, impossible profile, CV/speech-only\n")
    md.append("\n**Do NOT look at model_opinion.json until you've filled label_sheet.csv.**\n")
    md.append("\nWrite your tier for each in `human_eval/label_sheet.csv`.\n")
    md.append("\n---\n")

    for n, cid in enumerate(selected, 1):
        c = profiles[cid]
        p = c['profile']
        s = c.get('redrob_signals', {})
        md.append(f"\n## Candidate {n}  (`{cid}`)\n")
        md.append(f"- **Headline:** {p.get('headline','')}")
        md.append(f"- **Current:** {p.get('current_title','')} @ {p.get('current_company','')} "
                  f"({p.get('current_company_size','')}, {p.get('current_industry','')})")
        md.append(f"- **YOE:** {p.get('years_of_experience','')}  |  "
                  f"**Location:** {p.get('location','')}, {p.get('country','')}")
        summary = p.get('summary', '')
        if summary:
            md.append(f"- **Summary:** {summary[:400]}")
        md.append(f"\n  **Career history:**")
        for r in c.get('career_history', []):
            md.append(f"  - **{r.get('title','')}** @ {r.get('company','')} "
                      f"({r.get('start_date','')} to {r.get('end_date') or 'present'}, "
                      f"{r.get('duration_months','')}mo)")
            desc = r.get('description', '')
            if desc:
                md.append(f"    > {desc[:300]}")
        edu = c.get('education', [])
        if edu:
            md.append(f"\n  **Education:** " + "; ".join(
                f"{e.get('degree','')} {e.get('field_of_study','')} @ {e.get('institution','')}"
                for e in edu))
        # Behavioral signals (these matter per JD)
        md.append(f"\n  **Signals:** last_active={s.get('last_active_date','')}, "
                  f"open_to_work={s.get('open_to_work_flag','')}, "
                  f"response_rate={s.get('recruiter_response_rate','')}, "
                  f"notice_days={s.get('notice_period_days','')}, "
                  f"applications_30d={s.get('applications_submitted_30d','')}")
        # Skills (show but remind: this is the trap surface)
        skills = c.get('skills', [])
        if skills:
            top_skills = ", ".join(f"{sk.get('name','')}({sk.get('proficiency','')[:3]})"
                                   for sk in skills[:12])
            md.append(f"  **Skills (self-reported — beware keyword-stuffing):** {top_skills}")
        md.append(f"\n  **YOUR TIER (0-5): ____**\n")
        md.append("---")

    (OUT / 'profiles_to_label.md').write_text("\n".join(md), encoding='utf-8')

    # ---- Blank label sheet ----
    with open(OUT / 'label_sheet.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['candidate_id', 'your_tier'])
        for cid in selected:
            w.writerow([cid, ''])

    # ---- Hidden model opinion (revealed after labeling) ----
    model_op = {cid: {'model_rank': rank_of.get(cid, 99999),
                      'in_top100': rank_of.get(cid, 99999) <= 100,
                      'is_honeypot': bool(hp[cand_ids.index(cid)])}
                for cid in selected}
    with open(OUT / 'model_opinion.json', 'w') as f:
        json.dump(model_op, f, indent=2)

    print(f"Generated blind labeling packet for {len(selected)} candidates:")
    print(f"  human_eval/profiles_to_label.md  <- read this")
    print(f"  human_eval/label_sheet.csv       <- fill in your_tier (0-5)")
    print(f"  human_eval/model_opinion.json    <- DON'T open until you've labeled")
    print(f"\nThen run: python human_eval/score_agreement.py")
    print(f"\nStratification (model rank bands): top-10, 11-40, 41-100, 101-1k, 1k-20k,")
    print(f"  + CAND_0000031 (plain-language Tier-5 test) + 2 honeypots + 2 stuffers")


if __name__ == '__main__':
    main()
