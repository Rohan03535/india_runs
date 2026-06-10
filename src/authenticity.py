"""
authenticity.py — Claim-vs-Evidence consistency / fake-experience detection.

The dataset (and real recruiting) is full of profiles that LOOK strong on the
surface but whose claims aren't backed by what they actually did:
  * a "Senior NLP Engineer" whose role descriptions are all backend/QA/sales,
  * a graphic designer with RAG / FAISS / LangChain stuffed into their skills,
  * a headline claiming "14 yrs" while the summary says "4.8 yrs".

A keyword or embedding system rewards the buzzwords. A system that UNDERSTANDS
reads the evidence (what the candidate actually did, in their role prose) and
checks whether it SUPPORTS the claims (title, self-reported skills, headline,
summary). Measured on the gold set, tier-0 fakes self-report ~2.9 advanced ML
skills but have domain_count 0.0 in their prose — the genuine tier-5s have
domain_count ~4.0. This module turns that gap into an explicit, explainable
authenticity score + a soft penalty + human-readable flags for the reasoning.

This is read-only over already-extracted features + the raw profile; it adds no
network/LLM dependency (hackathon-safe).
"""

import re

# ML/IR skills that, when self-reported as advanced/expert, are claims we expect
# to see corroborated in the actual career prose if genuine.
ML_SKILL_TOKENS = [
    'machine learning', 'deep learning', 'nlp', 'natural language', 'tensorflow',
    'pytorch', 'llm', 'rag', 'embedding', 'vector search', 'vector database',
    'recommendation', 'recsys', 'ranking', 'learning to rank', 'transformers',
    'fine-tun', 'semantic search', 'information retrieval', 'faiss', 'pinecone',
    'weaviate', 'qdrant', 'milvus', 'bm25', 'elasticsearch', 'opensearch',
    'lora', 'qlora', 'peft', 'sentence transformers', 'bert', 'diffusion',
    'collaborative filtering', 'feature engineering', 'mlflow', 'kubeflow',
]

NONTECH_TITLE_TOKENS = (
    'marketing', 'sales', 'hr ', 'human resource', 'recruit', 'accountant',
    'finance', 'operations manager', 'graphic', 'designer', 'content writer',
    'copywriter', 'project manager', 'business analyst', 'customer support',
    'customer success', 'account manager', 'supply chain', 'civil engineer',
    'mechanical engineer',
)


def _prose(candidate, feats):
    p = feats.get('career_prose') or ''
    if p:
        return p.lower()
    # reconstruct if not precomputed
    parts = []
    prof = candidate.get('profile', {})
    parts.append(prof.get('summary', '') or '')
    for r in candidate.get('career_history', []):
        parts.append(r.get('description', '') or '')
        parts.append(r.get('title', '') or '')
    return ' '.join(parts).lower()


def compute_authenticity(candidate, feats):
    """Return a dict: authenticity_score [0,1], penalty multiplier, and flags."""
    prof = candidate.get('profile', {})
    prose = _prose(candidate, feats)
    title = (prof.get('current_title') or '').lower()
    headline = (prof.get('headline') or '').lower()
    summary = (prof.get('summary') or '').lower()

    # ---- CLAIMS ----
    adv_ml_skills = []
    for sk in candidate.get('skills', []):
        name = (sk.get('name') or '').lower()
        prof_lvl = (sk.get('proficiency') or '').lower()
        if prof_lvl in ('advanced', 'expert') and any(t in name for t in ML_SKILL_TOKENS):
            adv_ml_skills.append(name)
    n_claim = len(adv_ml_skills)
    title_claims_ml = any(t in title for t in
                          ('machine learning', 'ml engineer', 'ai engineer',
                           'data scientist', 'nlp', 'applied scientist',
                           'research scientist', 'search engineer', 'ranking',
                           'recommendation', 'applied ml', 'deep learning'))
    summary_claims_domain = bool(re.search(
        r'\b(search|ranking|retrieval|recommendation|recsys|embedding)\b', summary))
    nontech_title = any(t in title for t in NONTECH_TITLE_TOKENS)

    # ---- EVIDENCE (what the work actually shows + Redrob-VERIFIED signals) ----
    domain_count = feats.get('domain_count', 0)
    has_prod = feats.get('has_prod_deploy', False)
    depth = (feats.get('ranking_depth', 0) + feats.get('eval_depth', 0)
             + feats.get('retrieval_depth', 0) + feats.get('recsys_depth', 0))
    # how many claimed advanced ML skills are actually mentioned in the work prose?
    corroborated = sum(1 for s in adv_ml_skills
                       if any(tok in prose for tok in s.split() if len(tok) > 3) or s in prose)
    corro_ratio = corroborated / n_claim if n_claim else 1.0

    # Redrob's OWN verified signals — a third, independent view of the claims:
    signals = candidate.get('redrob_signals', {}) or {}
    assess = signals.get('skill_assessment_scores', {}) or {}
    ml_assess = [float(v) for k, v in assess.items()
                 if any(t in k.lower() for t in ML_SKILL_TOKENS)]
    n_ml_assess = len(ml_assess)
    mean_ml_assess = (sum(ml_assess) / n_ml_assess) if n_ml_assess else -1.0
    github = float(signals.get('github_activity_score', -1))
    verified_ml = (n_ml_assess >= 1 and mean_ml_assess >= 50) or github >= 40

    evidence = (domain_count + (2 if has_prod else 0) + min(depth, 4)
                + (3 if (n_ml_assess >= 1 and mean_ml_assess >= 50) else 0)
                + (2 if github >= 50 else 0))

    # ---- inconsistencies ----
    flags = []
    score = 1.0

    # 1) Skill stuffing: claims advanced ML skills, backed by NEITHER the work prose
    #    NOR Redrob's verified assessments/GitHub. Strongest fraud signature
    #    (gold tier-0 fakes: ~2.4 advanced ML skills claimed, 0 ML assessments taken).
    if n_claim >= 3 and domain_count == 0 and not has_prod and not verified_ml:
        score -= 0.55
        verif = ("no verified ML assessments" if n_ml_assess == 0
                 else f"low ML assessment ({mean_ml_assess:.0f}/100)")
        gh = " and minimal GitHub activity" if 0 <= github < 10 else ""
        flags.append(f"self-reports {n_claim} advanced ML skills but career prose shows "
                     f"no ML/IR work, {verif}{gh} — unsupported skill claims")
    elif n_claim >= 2 and corro_ratio < 0.25 and domain_count == 0 and not verified_ml:
        score -= 0.35
        flags.append(f"{n_claim} advanced ML skills claimed, only {corroborated} "
                     f"corroborated by described work and none by verified assessments")

    # 2) Title-vs-evidence mismatch: ML title but the actual work isn't ML.
    if title_claims_ml and evidence == 0:
        score -= 0.30
        flags.append(f"title '{prof.get('current_title','')}' implies ML, but neither the "
                     f"role descriptions nor verified assessments evidence ML/IR work")

    # 3) Non-tech career dressed up with AI keywords (the classic trap).
    if nontech_title and (n_claim >= 2 or summary_claims_domain):
        score -= 0.30
        flags.append("non-technical career with AI keywords added to skills/summary")

    # 4) Headline / summary YOE inflation vs the calendar span of the career.
    yoe = prof.get('years_of_experience', 0) or 0
    m = re.search(r'(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years|yrs)', summary)
    if m:
        claimed_yoe = float(m.group(1))
        if abs(claimed_yoe - yoe) >= 4:
            score -= 0.20
            flags.append(f"summary claims ~{claimed_yoe:.0f} yrs vs {yoe:.0f} on record "
                         f"(inconsistent experience claim)")

    # 5) Career-trajectory coherence: does the progression make sense?
    hist = candidate.get('career_history', [])

    def _seniority(t):
        t = (t or '').lower()
        if any(w in t for w in ('principal', 'staff', 'director', ' vp', 'head of', 'chief')):
            return 4
        if any(w in t for w in ('lead', 'senior', 'sr ', 'sr.')):
            return 3
        if any(w in t for w in ('junior', 'jr ', 'associate', 'intern', 'trainee')):
            return 1
        return 2
    cur_sen = _seniority(title)
    # title inflation: Staff/Principal-level title with too little total experience
    if cur_sen >= 4 and 0 < yoe < 4:
        score -= 0.20
        flags.append(f"'{prof.get('current_title','')}' is a Staff/Principal-level "
                     f"title at only {yoe:.0f} yrs total experience (title inflation)")
    # seniority regression: an earlier role was >=2 levels more senior than current
    past_sen = [_seniority(r.get('title')) for r in hist if not r.get('is_current')]
    if past_sen and (max(past_sen) - cur_sen) >= 2:
        score -= 0.12
        flags.append("career seniority regressed sharply from an earlier, more senior "
                     "title (atypical trajectory)")

    score = max(0.0, min(1.0, score))
    # soft multiplier: full trust at score>=0.8, down to 0.35 at score 0.
    penalty = 0.35 + 0.65 * score
    return {
        'authenticity_score': round(score, 3),
        'authenticity_penalty': round(penalty, 3),
        'n_claimed_adv_ml_skills': n_claim,
        'corroboration_ratio': round(corro_ratio, 2),
        'evidence_strength': evidence,
        'n_ml_assessments': n_ml_assess,
        'mean_ml_assessment': round(mean_ml_assess, 1),
        'github_activity': github,
        'verified_ml': verified_ml,
        'flags': flags,
    }


if __name__ == '__main__':
    import json, sys, pickle
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    feats_all = pickle.load(open('artifacts/features.pkl', 'rb'))
    ids = pickle.load(open('artifacts/candidate_ids.pkl', 'rb'))
    idx = {c: i for i, c in enumerate(ids)}
    want = sys.argv[1:] or ['CAND_0006015', 'CAND_0008046', 'CAND_0011687', 'CAND_0068811']
    found = {}
    for line in open('data/candidates.jsonl', encoding='utf-8'):
        c = json.loads(line)
        if c['candidate_id'] in want:
            found[c['candidate_id']] = c
        if len(found) == len(want):
            break
    for cid in want:
        if cid in found:
            a = compute_authenticity(found[cid], feats_all[idx[cid]])
            print(f"\n{cid} ({found[cid]['profile'].get('current_title')}):")
            for k, v in a.items():
                print(f"  {k}: {v}")
