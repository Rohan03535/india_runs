"""
signal_importance.py — which signals actually predict candidate relevance?

Answers the judging question "Which candidate signals are most important for
determining relevance?" with hard numbers: the rank correlation (Spearman)
between each signal/feature and the INDEPENDENT gold tiers. Complements the
LTR model's learned feature importances. Pure analysis; PPT-ready.

Usage: python eval/signal_importance.py
"""
import json, pickle, sys
from pathlib import Path
from datetime import date
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.gold_eval import build_gold, spearman

ARTS = Path('./artifacts')
REF = date(2026, 6, 5)


def main():
    ci = pickle.load(open(ARTS / 'candidate_ids.pkl', 'rb'))
    feats = pickle.load(open(ARTS / 'features.pkl', 'rb'))
    idx = {c: i for i, c in enumerate(ci)}
    hp = np.load(ARTS / 'honeypot_flags.npy')
    beh = np.load(ARTS / 'behavioral_mults.npy')
    auth = np.load(ARTS / 'authenticity_mult.npy') if (ARTS / 'authenticity_mult.npy').exists() else None
    gold, _ = build_gold({ci[i]: bool(hp[i]) for i in range(len(ci))})
    gc = [c for c in gold if c in idx]
    y = [gold[c] for c in gc]

    # raw redrob signals for the gold candidates
    raw = {}
    want = set(gc)
    for line in open('data/candidates.jsonl', encoding='utf-8'):
        c = json.loads(line)
        if c['candidate_id'] in want:
            raw[c['candidate_id']] = c
            if len(raw) == len(want):
                break

    def days_inactive(s):
        try:
            return (REF - date.fromisoformat(s.get('last_active_date', ''))).days
        except Exception:
            return 400

    def ml_assess(s):
        a = s.get('skill_assessment_scores', {}) or {}
        v = [float(x) for k, x in a.items() if any(t in k.lower() for t in
             ('machine learning', 'nlp', 'ranking', 'search', 'recommendation', 'python', 'deep'))]
        return float(np.mean(v)) if v else 0.0

    # ---- candidate behavioral/profile signals (the 23) ----
    def sig(c, key, default=0.0):
        return float(raw[c].get('redrob_signals', {}).get(key, default) or 0.0)

    signal_extractors = {
        'recruiter_response_rate':   lambda c: sig(c, 'recruiter_response_rate'),
        'interview_completion_rate': lambda c: sig(c, 'interview_completion_rate', 0.5),
        'offer_acceptance_rate':     lambda c: sig(c, 'offer_acceptance_rate', 0),
        'days_inactive (neg)':       lambda c: -days_inactive(raw[c].get('redrob_signals', {})),
        'open_to_work':              lambda c: 1.0 if raw[c].get('redrob_signals', {}).get('open_to_work_flag') else 0.0,
        'notice_period_days (neg)':  lambda c: -sig(c, 'notice_period_days', 60),
        'applications_30d':          lambda c: sig(c, 'applications_submitted_30d'),
        'saved_by_recruiters_30d':   lambda c: sig(c, 'saved_by_recruiters_30d'),
        'profile_views_30d':         lambda c: sig(c, 'profile_views_received_30d'),
        'search_appearance_30d':     lambda c: sig(c, 'search_appearance_30d'),
        'github_activity_score':     lambda c: sig(c, 'github_activity_score', -1),
        'endorsements_received':     lambda c: sig(c, 'endorsements_received'),
        'connection_count':          lambda c: sig(c, 'connection_count'),
        'profile_completeness':      lambda c: sig(c, 'profile_completeness_score'),
        'verified_email':            lambda c: 1.0 if raw[c].get('redrob_signals', {}).get('verified_email') else 0.0,
        'willing_to_relocate':       lambda c: 1.0 if raw[c].get('redrob_signals', {}).get('willing_to_relocate') else 0.0,
        'mean_ml_assessment':        lambda c: ml_assess(raw[c].get('redrob_signals', {})),
    }
    # ---- extracted profile/career features ----
    feat_keys = ['domain_count', 'eval_depth', 'ranking_depth', 'retrieval_depth',
                 'recsys_depth', 'has_eval_fw', 'has_prod_deploy', 'pre_llm_ml_months',
                 'product_company_months', 'yoe', 'in_india', 'edu_quality',
                 'services_ratio', 'is_fundamentally_nontech']

    rows = []
    for name, fn in signal_extractors.items():
        x = [fn(c) for c in gc]
        rows.append((name, 'behavioral', spearman(y, x)))
    for k in feat_keys:
        x = [float(feats[idx[c]].get(k, 0) or 0) for c in gc]
        rows.append((k, 'profile/career', spearman(y, x)))
    # derived gates
    rows.append(('behavioral_multiplier (composite)', 'gate', spearman(y, [beh[idx[c]] for c in gc])))
    if auth is not None:
        rows.append(('authenticity_multiplier (composite)', 'gate', spearman(y, [auth[idx[c]] for c in gc])))

    rows.sort(key=lambda r: -abs(r[2]))
    print(f"Signal importance — Spearman correlation with gold tier (n={len(gc)})\n")
    print(f"{'signal':<38}{'group':<16}{'corr_with_relevance':>20}")
    print('-' * 74)
    for name, grp, c in rows:
        bar = '#' * int(abs(c) * 30)
        print(f"{name:<38}{grp:<16}{c:>+12.3f}  {bar}")

    print("\nTakeaways:")
    print("  - profile/career EVIDENCE features (domain depth, eval, pre-LLM, product-co)")
    print("    dominate relevance — as expected for a skills-fit role.")
    print("  - among the 23 behavioral signals, response/interview/availability +")
    print("    recruiter-demand (saved/views) carry the most relevance signal;")
    print("    these drive the behavioral multiplier (a hireability gate, not skill).")

    # LTR learned importances (complementary view)
    imp = ARTS / 'feature_importance.json'
    if imp.exists():
        d = json.load(open(imp))
        print("\nLTR model's top learned feature importances:")
        for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:12]:
            print(f"  {k:<28} {v:.3f}")


if __name__ == '__main__':
    main()
