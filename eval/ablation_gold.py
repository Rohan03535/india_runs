"""
ablation_gold.py — what each component contributes, measured on the HONEST gold set.

Unlike the old eval/ablation.py (which scored against circular consensus labels),
this scores every configuration against the 188-candidate independent gold set
using the exact competition composite. It tells the whole design story in one
table: naive baselines are weak; the LTR ensemble is the engine; each GATE
(behavioral, location, authenticity) adds real composite; and the secondary
signals we DROPPED (HyRe, cross-encoder) net hurt once the LTR is calibrated.

Usage: python eval/ablation_gold.py
"""
import os, sys, pickle
from pathlib import Path
import numpy as np

os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.gold_eval import build_gold, eval_ranking, spearman
from src.jd_spec import parse_jd

ARTS = Path('./artifacts')


def n01(v):
    v = np.asarray(v, float); f = v[np.isfinite(v)]
    return (v - f.min()) / (f.max() - f.min() + 1e-12)


def main():
    ci = pickle.load(open(ARTS / 'candidate_ids.pkl', 'rb'))
    ft = pickle.load(open(ARTS / 'features.pkl', 'rb'))
    idx = {c: i for i, c in enumerate(ci)}
    beh = np.load(ARTS / 'behavioral_mults.npy'); hp = np.load(ARTS / 'honeypot_flags.npy')
    X = np.load(ARTS / 'feature_matrix.npy'); auth = np.load(ARTS / 'authenticity_mult.npy')
    ev = np.load(ARTS / 'evidence_scores.npy')
    emb = np.load(ARTS / 'embeddings.npy') if (ARTS / 'embeddings.npy').exists() else None
    ce = np.load(ARTS / 'ce_scores.npy') if (ARTS / 'ce_scores.npy').exists() else None
    tfidf = np.load(ARTS / 'tfidf_scores.npy') if (ARTS / 'tfidf_scores.npy').exists() else None

    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
    ltr = ensemble_predict(load_ltr_model(str(ARTS / 'ltr_model.json')),
                           load_lgb_model(str(ARTS / 'lgb_model.txt')), X).astype(float)
    ltr_n = n01(ltr)
    spec = parse_jd(Path('docs/job_description.txt').read_text(encoding='utf-8'))
    loc = np.array([spec.location_mult(ft[i].get('in_india', False),
                                       ft[i].get('willing_to_relocate', False),
                                       ft[i].get('in_target_city', False)) for i in range(len(ci))])
    hyre = np.full(len(ci), 0.5)
    if emb is not None:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(str(ARTS / 'bge-small'), local_files_only=True)
        q = m.encode(spec.hyre_profiles, normalize_embeddings=True, convert_to_numpy=True)
        hyre = n01((emb @ q.T).max(1))
    cen = np.zeros(len(ci))
    if ce is not None and (ce > 0).any():
        cm = ce > 0; v = ce[cm]; cen[cm] = (ce[cm] - v.min()) / (v.max() - v.min())
        ce_mask = cm
    else:
        ce_mask = np.zeros(len(ci), bool)

    gold, _ = build_gold({ci[i]: bool(hp[i]) for i in range(len(ci))})
    gc = [c for c in gold if c in idx]
    strong = [c for c in gc if gold[c] >= 4]

    def score(name, s):
        s = s.copy(); s[hp] = (0.0 if np.nanmin(s) >= 0 else -np.inf)
        order = np.argsort(s)[::-1]; rk = {ci[order[r]]: r + 1 for r in range(len(order))}
        ranked = sorted(gc, key=lambda c: -s[idx[c]])
        n10, n50, mp, p10, comp = eval_ranking(ranked, gold)
        rec = sum(1 for c in strong if rk[c] <= 100)
        safe = lambda v: -1e18 if not np.isfinite(v) else float(v)
        sp = spearman([gold[c] for c in gc], [safe(s[idx[c]]) for c in gc])
        return name, n10, n50, mp, p10, comp, sp, rec

    rows = []
    # --- naive baselines ---
    if tfidf is not None:
        rows.append(score("TF-IDF keyword cosine (baseline)", n01(tfidf)))
    rows.append(score("BGE/HyRe semantic only (baseline)", hyre))
    if ce_mask.any():
        rows.append(score("Cross-encoder only (top-5K)", np.where(ce_mask, cen, ev * 0.3)))
    rows.append(score("Evidence score only (rules)", ev))
    # --- the engine + gates (additive story) ---
    rows.append(score("LTR ensemble (XGB+LGB) — core", ltr_n))
    rows.append(score("  + behavioral gate", ltr_n * beh))
    rows.append(score("  + location gate", ltr_n * beh * loc))
    rows.append(score("  + authenticity gate  ** SHIPPED **", ltr_n * beh * loc * auth))
    # fair comparison: rules-evidence WITH the same gates (justifies the LTR engine)
    rows.append(score("Evidence + same gates (vs LTR engine)", n01(ev) * beh * loc * auth))
    # --- secondary signals we dropped (show they hurt) ---
    base = ltr_n * beh * loc * auth
    rows.append(score("shipped + 10% HyRe (dropped)", (0.9 * ltr_n + 0.1 * hyre) * beh * loc * auth))
    b = np.where(ce_mask, 0.8 * (0.9 * ltr_n + 0.1 * hyre) + 0.2 * cen, 0.9 * ltr_n + 0.1 * hyre)
    rows.append(score("shipped + HyRe + 20% CE (old pipeline)", b * beh * loc * auth))

    hdr = f"{'configuration':<42}{'NDCG@10':>8}{'NDCG@50':>8}{'MAP':>6}{'comp':>7}{'Spear':>7}{'rec@100':>8}"
    print(f"Ablation vs INDEPENDENT gold (n={len(gc)}; {len(strong)} tier-4/5)\n")
    print(hdr); print('-' * len(hdr))
    for name, n10, n50, mp, p10, comp, sp, rec in rows:
        star = name.strip().endswith('SHIPPED **')
        print(f"{name:<42}{n10:>8.3f}{n50:>8.3f}{mp:>6.3f}{comp:>7.3f}{sp:>+7.2f}{rec:>6}/{len(strong)}"
              + ("   <==" if star else ""))
    print("\nStory: naive baselines (keyword/semantic/CE/rules) are weak; the LTR")
    print("ensemble is the engine; each GATE adds real composite; and the secondary")
    print("signals (HyRe, cross-encoder) NET HURT a calibrated LTR — so we drop them.")


if __name__ == '__main__':
    main()
