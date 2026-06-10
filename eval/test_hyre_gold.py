"""
test_hyre_gold.py — Re-open the "does semantic help?" question on the HONEST gold
set, using ConFit-v2-style Hypothetical Resume Embedding (HyRe).

Background: the previous ablation concluded BGE/cross-encoder "hurt" — but that
was measured against the circular consensus labels (which agree with truth only
55% of the time). And the semantic query was a keyword BAG (rank.py JD_QUERY),
which embeds poorly against narrative profiles. ConFit v2 (arxiv 2502.12361)
shows the fix: embed a hypothetical IDEAL CANDIDATE PROFILE written in the same
prose style as the corpus, then match against THAT (+17.5% nDCG).

This script:
  1. builds HyRe query embeddings (ideal-candidate profiles, narrative style),
  2. computes cosine to all candidates using the existing BGE embeddings,
  3. evaluates pure-LTR vs pure-HyRe vs several blends AGAINST THE GOLD SET,
  4. shows how the specific under-ranked gold tier-5s move under each.

Usage: python eval/test_hyre_gold.py
"""

import os
import sys
import pickle
from pathlib import Path

import numpy as np

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.gold_eval import build_gold, eval_ranking, spearman   # reuse honest referee

ARTS = Path('./artifacts')

# Hypothetical ideal-candidate profiles (narrative style == embedded corpus style:
# headline + summary). Multiple archetypes; we use the MAX cosine over them so a
# candidate strong on any facet of the JD scores high (HyRe ensemble).
HYRE_PROFILES = [
    ("Senior AI Engineer | Search, Ranking & Retrieval. "
     "Senior AI engineer with 7 years of hands-on experience building production "
     "machine learning systems with a focus on search, retrieval, ranking and "
     "recommendation at product companies. Shipped end-to-end learning-to-rank and "
     "semantic search to real users at scale; owns the offline-online evaluation "
     "framework (NDCG, MRR, MAP) calibrated against live A/B tests."),
    ("Applied ML Engineer | Recommendation & Embeddings. "
     "Machine learning engineer who built and deployed recommendation systems and "
     "hybrid retrieval (BM25 + dense vector embeddings, FAISS) serving millions of "
     "users in production. Strong pre-LLM applied ML foundations: feature "
     "engineering, XGBoost/LightGBM ranking, embedding model selection and drift."),
    ("Machine Learning Engineer | Information Retrieval. "
     "Engineer who migrated keyword search to embedding-based retrieval at a product "
     "company, designed the relevance labeling and evaluation pipeline, and improved "
     "ranking quality measured by NDCG. Comfortable shipping a working ranker fast "
     "and iterating from real user feedback."),
]


def norm01(v):
    v = np.asarray(v, dtype=np.float64)
    finite = v[np.isfinite(v)]
    mn, mx = finite.min(), finite.max()
    out = np.where(np.isfinite(v), (v - mn) / (mx - mn + 1e-12), 0.0)
    return out.astype(np.float32)


def main():
    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        cand_ids = pickle.load(f)
    idx_of = {c: i for i, c in enumerate(cand_ids)}
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')
    emb = np.load(ARTS / 'embeddings.npy')          # (N,384) normalized
    X = np.load(ARTS / 'feature_matrix.npy')

    honeypot_by_cid = {cand_ids[i]: bool(hp[i]) for i in range(len(cand_ids))}
    gold, _ = build_gold(honeypot_by_cid)
    gold_cids = [c for c in gold if c in idx_of]

    # ---- LTR ensemble (current production signal) ----
    from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict
    xgb = load_ltr_model(str(ARTS / 'ltr_model.json'))
    lgb = load_lgb_model(str(ARTS / 'lgb_model.txt'))
    ltr = ensemble_predict(xgb, lgb, X).astype(np.float64)
    ltr_n = norm01(ltr)

    # ---- HyRe cosine (max over ideal-profile archetypes) ----
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(ARTS / 'bge-small'), local_files_only=True)
    q = model.encode(HYRE_PROFILES, normalize_embeddings=True, convert_to_numpy=True)
    cos = (emb @ q.T)                 # (N, k)
    hyre = cos.max(axis=1)            # best-matching archetype
    hyre_n = norm01(hyre)

    # also the OLD keyword-bag query, for contrast
    from rank import JD_QUERY
    qj = model.encode([JD_QUERY], normalize_embeddings=True, convert_to_numpy=True)[0]
    kw_n = norm01(emb @ qj)

    # ---- candidate blends (all × behavioral, honeypots killed) ----
    def finalize(score):
        s = score.astype(np.float64).copy()
        s = s * beh
        s[hp] = -np.inf
        return s

    configs = {
        "pure LTR (current submission)": ltr_n,
        "pure HyRe cosine":              hyre_n,
        "pure keyword-bag cosine (old)": kw_n,
        "LTR 0.85 + HyRe 0.15":          0.85 * ltr_n + 0.15 * hyre_n,
        "LTR 0.75 + HyRe 0.25":          0.75 * ltr_n + 0.25 * hyre_n,
        "LTR 0.65 + HyRe 0.35":          0.65 * ltr_n + 0.35 * hyre_n,
        "LTR 0.55 + HyRe 0.45":          0.55 * ltr_n + 0.45 * hyre_n,
        "max(LTR, HyRe) [rescue]":       np.maximum(ltr_n, hyre_n),
    }

    # under-ranked gold tier-5s to watch
    watch = [c for c in gold_cids if gold[c] == 5]

    print(f"Gold set: {len(gold_cids)} candidates | watching {len(watch)} gold tier-5s\n")
    hdr = f"{'config':<32}{'NDCG@10':>9}{'NDCG@50':>9}{'comp':>8}{'Spear':>8}{'t5_in100':>10}"
    print(hdr); print('-' * len(hdr))

    rows = []
    for name, sc in configs.items():
        s = finalize(sc)
        order = np.argsort(s)[::-1]
        grank = {cand_ids[i]: r + 1 for r, i in enumerate(order)}
        ranked = sorted(gold_cids, key=lambda c: -s[idx_of[c]] if np.isfinite(s[idx_of[c]]) else 1e18)
        n10, n50, mp, p10, comp = eval_ranking(ranked, gold)
        safe = lambda v: -1e18 if not np.isfinite(v) else float(v)
        sp = spearman([gold[c] for c in gold_cids], [safe(s[idx_of[c]]) for c in gold_cids])
        t5_in100 = sum(1 for c in watch if grank.get(c, 10**9) <= 100)
        rows.append((name, n10, n50, comp, sp, t5_in100))
        print(f"{name:<32}{n10:>9.3f}{n50:>9.3f}{comp:>8.3f}{sp:>+8.3f}{t5_in100:>7}/{len(watch)}")

    best = max(rows, key=lambda r: r[3])
    print(f"\nBest composite vs GOLD: '{best[0]}' = {best[3]:.3f} "
          f"(pure-LTR baseline = {rows[0][3]:.3f}, delta {best[3]-rows[0][3]:+.3f})")

    # show movement of the previously under-ranked tier-5s
    print("\nMovement of gold tier-5 candidates (global rank):")
    base = finalize(ltr_n); bo = np.argsort(base)[::-1]
    brank = {cand_ids[i]: r + 1 for r, i in enumerate(bo)}
    bestsc = finalize(dict(zip(configs.keys(), configs.values()))[best[0]])
    xo = np.argsort(bestsc)[::-1]
    xrank = {cand_ids[i]: r + 1 for r, i in enumerate(xo)}
    for c in sorted(watch, key=lambda c: brank.get(c, 0), reverse=True):
        print(f"  {c}  LTR #{brank.get(c)} -> {best[0]} #{xrank.get(c)}")


if __name__ == '__main__':
    main()
