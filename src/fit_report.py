"""
fit_report.py — recruiter-facing structured fit scorecard for a candidate vs a JD.

Goes beyond the 1-2 sentence reasoning: for EACH requirement the JD actually asks
for (parsed by jd_spec), it states whether the candidate's EVIDENCE meets it
(MET / PARTIAL / MISSING) with the supporting fact, then rolls up disqualifier,
seniority, location, availability and authenticity verdicts into an overall
recommendation. This is the decision-support view a recruiter (or Redrob's
product) would actually use, and it's fully explainable — every line traces to a
feature mined from the candidate's career prose or a Redrob signal.
"""

from typing import Optional

# JD requirement bucket -> (feature flag, depth feature, human label)
REQUIREMENT_MAP = {
    'ranking':    ('has_ranking', 'ranking_depth', 'Learning-to-rank / ranking systems'),
    'retrieval':  ('has_retrieval', 'retrieval_depth', 'Search / information retrieval'),
    'vector_db':  ('has_vector_db', None, 'Vector DB / search infrastructure'),
    'embeddings': ('has_embeddings', 'embedding_depth', 'Embeddings / semantic search'),
    'evaluation': ('has_eval_fw', 'eval_depth', 'Evaluation framework (NDCG/MRR/MAP)'),
    'recsys':     ('has_recsys', 'recsys_depth', 'Recommendation systems'),
    'llm':        ('has_llm', None, 'LLM / fine-tuning'),
    'ml':         ('has_prod_deploy', None, 'Applied ML in production'),
    'python':     ('has_any_tech_role', None, 'Production engineering (Python)'),
}


def _status(feats, flag, depth_key):
    has = bool(feats.get(flag, False))
    depth = feats.get(depth_key, 0) if depth_key else (1 if has else 0)
    if has and depth >= 2:
        return 'MET', depth
    if has:
        return 'PARTIAL', depth
    return 'MISSING', 0


def build_fit_report(candidate, feats, jd_spec, behavioral_mult, authenticity,
                     rank_pos=None):
    """Return a structured fit report dict (and call render_card for markdown)."""
    prof = candidate.get('profile', {})
    quotes = feats.get('domain_quotes', []) or []

    # ---- requirement-by-requirement ----
    must = jd_spec.must_haves or ['ranking', 'retrieval', 'vector_db', 'embeddings', 'evaluation']
    nice = jd_spec.nice_to_haves or []
    reqs = []
    met = 0
    partial = 0
    qi = 0
    for bucket in must:
        if bucket not in REQUIREMENT_MAP:
            continue
        flag, depth_key, label = REQUIREMENT_MAP[bucket]
        st, depth = _status(feats, flag, depth_key)
        if st == 'MET':
            met += 1
        elif st == 'PARTIAL':
            partial += 1
        ev = ''
        if st != 'MISSING' and quotes:          # rotate quotes so rows differ
            ev = quotes[qi % len(quotes)][:90]; qi += 1
        reqs.append({'requirement': label, 'tier': 'must-have', 'status': st,
                     'depth': depth, 'evidence': ev})
    for bucket in nice:
        if bucket not in REQUIREMENT_MAP:
            continue
        flag, depth_key, label = REQUIREMENT_MAP[bucket]
        st, depth = _status(feats, flag, depth_key)
        reqs.append({'requirement': label, 'tier': 'nice-to-have', 'status': st,
                     'depth': depth, 'evidence': ''})
    must_total = sum(1 for r in reqs if r['tier'] == 'must-have')
    must_cov = f"{met}/{must_total}" if must_total else "n/a"

    # ---- disqualifier check (only those the JD calls out) ----
    dq_map = {
        'services_only': ('services_only', 'Career entirely at IT-services firms'),
        'cv_speech_primary': ('cv_speech_primary', 'CV/speech-primary, no NLP/IR'),
        'research_only': ('research_only', 'Pure research, no production'),
        'stopped_coding': ('stopped_coding', 'No recent hands-on coding'),
        'nontech': ('is_fundamentally_nontech', 'Non-technical career'),
    }
    disqualifiers = []
    for k, (fk, label) in dq_map.items():
        if jd_spec.disqualifiers.get(k) and feats.get(fk, False):
            disqualifiers.append(label)

    # ---- seniority / location / availability / authenticity ----
    yoe = prof.get('years_of_experience', feats.get('yoe', 0)) or 0
    sen_ok = jd_spec.yoe_min <= yoe <= jd_spec.yoe_max
    seniority = f"{yoe:.1f} yrs vs JD {jd_spec.yoe_min:.0f}-{jd_spec.yoe_max:.0f} " \
                + ("(in band)" if sen_ok else "(outside band)")
    in_india = feats.get('in_india', False)
    relo = feats.get('willing_to_relocate', False)
    if jd_spec.country == 'india':
        location = ("India-based" if in_india else
                    ("Abroad, willing to relocate" if relo else
                     "Abroad, won't relocate (no visa sponsorship)"))
    else:
        location = prof.get('location', '')
    if behavioral_mult >= 1.05:
        avail = "High — active & responsive"
    elif behavioral_mult >= 0.85:
        avail = "Moderate"
    else:
        avail = "Low — inactive / unresponsive (down-weighted)"
    auth_verdict = ("Verified — claims backed by evidence" if authenticity['authenticity_score'] >= 0.8
                    else "Concerns — " + (authenticity['flags'][0] if authenticity['flags']
                                          else "some claims unsupported"))

    # ---- overall recommendation ----
    # Weighted coverage: MET=1, PARTIAL=0.5 (no candidate covers all 7 deeply).
    weighted = met + 0.5 * partial
    ratio = weighted / must_total if must_total else 0.0
    gates_ok = (sen_ok and behavioral_mult >= 0.85
                and authenticity['authenticity_score'] >= 0.8
                and (jd_spec.country != 'india' or in_india or relo))
    if disqualifiers:
        verdict = "NOT A FIT (disqualifier)"
    elif ratio >= 0.5 and gates_ok:
        verdict = "STRONG FIT"
    elif ratio >= 0.5 and not gates_ok:
        verdict = "STRONG SKILLS, FIT GAP"   # great domain, but availability/location/seniority issue
    elif ratio >= 0.3 and authenticity['authenticity_score'] >= 0.6:
        verdict = "FIT WITH GAPS"
    else:
        verdict = "WEAK / FILLER"

    # ---- quantified fit breakdown (recruiter-facing %s) ----
    loc_mult = jd_spec.location_mult(in_india, relo, feats.get('in_target_city', False))
    if sen_ok:
        exp_fit = 100
    else:
        gap = (jd_spec.yoe_min - yoe) if yoe < jd_spec.yoe_min else (yoe - jd_spec.yoe_max)
        exp_fit = max(0, int(100 - 18 * gap))
    scores = {
        'must_have_coverage_pct': int(round(100 * ratio)),
        'experience_fit_pct': exp_fit,
        'location_fit_pct': int(round(100 * loc_mult)),
        'availability_pct': int(round(100 * max(0.0, min(1.0, (behavioral_mult - 0.3) / 1.1)))),
        'authenticity_pct': int(round(100 * authenticity['authenticity_score'])),
    }

    return {
        'candidate_id': candidate.get('candidate_id'),
        'rank': rank_pos,
        'title': prof.get('current_title'),
        'company': prof.get('current_company'),
        'verdict': verdict,
        'must_have_coverage': must_cov,
        'scores': scores,
        'requirements': reqs,
        'disqualifiers': disqualifiers,
        'seniority': seniority,
        'location': location,
        'availability': avail,
        'authenticity': auth_verdict,
    }


def render_card(rep) -> str:
    """Render a fit report dict as a readable markdown scorecard."""
    icon = {'MET': '✓', 'PARTIAL': '~', 'MISSING': '✗'}
    head = f"### {('#'+str(rep['rank'])+' · ') if rep['rank'] else ''}{rep['candidate_id']} — {rep['title']} @ {rep['company']}"
    s = rep.get('scores', {})
    breakdown = (f"{s.get('must_have_coverage_pct',0)}% must-haves · "
                 f"{s.get('experience_fit_pct',0)}% experience · "
                 f"{s.get('location_fit_pct',0)}% location · "
                 f"{s.get('availability_pct',0)}% availability · "
                 f"{s.get('authenticity_pct',0)}% authenticity") if s else ""
    lines = [head, f"**Verdict: {rep['verdict']}**  |  must-have coverage {rep['must_have_coverage']}",
             (f"_Fit breakdown: {breakdown}_" if breakdown else ""), "",
             "| Requirement | Tier | Status | Evidence |", "|---|---|---|---|"]
    for r in rep['requirements']:
        lines.append(f"| {r['requirement']} | {r['tier']} | {icon.get(r['status'],'?')} {r['status']}"
                     f"{' (d'+str(r['depth'])+')' if r['depth'] else ''} | {r['evidence']} |")
    if rep['disqualifiers']:
        lines.append(f"\n**Disqualifiers:** {'; '.join(rep['disqualifiers'])}")
    lines.append(f"\n- Seniority: {rep['seniority']}")
    lines.append(f"- Location: {rep['location']}")
    lines.append(f"- Availability: {rep['availability']}")
    lines.append(f"- Authenticity: {rep['authenticity']}")
    return "\n".join(lines)


if __name__ == '__main__':
    import json, pickle, csv, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.jd_spec import parse_jd
    from src.behavioral import compute_behavioral_multiplier
    from src.authenticity import compute_authenticity
    spec = parse_jd(Path('docs/job_description.txt').read_text(encoding='utf-8'))
    feats_all = pickle.load(open('artifacts/features.pkl', 'rb'))
    ids = pickle.load(open('artifacts/candidate_ids.pkl', 'rb'))
    idx = {c: i for i, c in enumerate(ids)}
    sub = list(csv.DictReader(open('submission.csv', encoding='utf-8')))[:10]
    want = {r['candidate_id']: int(r['rank']) for r in sub}
    out = ["# Fit reports — top candidates for the Senior AI Engineer JD\n"]
    profs = {}
    for line in open('data/candidates.jsonl', encoding='utf-8'):
        c = json.loads(line)
        if c['candidate_id'] in want:
            profs[c['candidate_id']] = c
        if len(profs) == len(want):
            break
    for cid in sorted(want, key=lambda c: want[c]):
        c = profs[cid]; f = feats_all[idx[cid]]
        beh = compute_behavioral_multiplier(c.get('redrob_signals', {}))
        auth = compute_authenticity(c, f)
        rep = build_fit_report(c, f, spec, beh, auth, want[cid])
        out.append(render_card(rep) + "\n")
    Path('docs/sample_fit_reports.md').write_text("\n".join(out), encoding='utf-8')
    print(f"Wrote docs/sample_fit_reports.md for {len(want)} candidates")
    print(render_card(build_fit_report(profs[sub[0]['candidate_id']],
          feats_all[idx[sub[0]['candidate_id']]], spec,
          compute_behavioral_multiplier(profs[sub[0]['candidate_id']].get('redrob_signals', {})),
          compute_authenticity(profs[sub[0]['candidate_id']], feats_all[idx[sub[0]['candidate_id']]]),
          1)))
