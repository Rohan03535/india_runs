"""
rank.py — Main ranking script. v2: Cross-encoder ensemble.

CONSTRAINTS (submission_spec.md):
  - <= 5 minutes wall-clock
  - <= 16 GB RAM, CPU only, NO network, <= 5 GB disk

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

Multi-stage pipeline:
  Stage 1 — LTR ensemble (XGBoost + LightGBM LambdaMART) — dominant signal
  Stage 2 — BM25 lexical recall blend
  Stage 3 — Cross-encoder scores (precomputed, loaded instantly from artifact)
  Stage 4 — Semantic similarity (BGE-small embeddings, if available)
  Stage 5 — Behavioral availability gate (multiplicative)
  Stage 6 — Honeypot floor, sort, top-100 CSV output
"""

import argparse
import csv
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

# Block network access at ranking time
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

sys.path.insert(0, str(Path(__file__).parent))
from src.reasoning import generate_reasoning

# ---- JD query for semantic embedding ----
# (kept for reference / fallback; the production path uses HyRe profiles below.)
JD_QUERY = (
    "Senior AI engineer machine learning ranking retrieval recommendation system "
    "embeddings vector database FAISS Elasticsearch search infrastructure "
    "NDCG MRR MAP evaluation framework offline online A/B testing "
    "production deployment real users at scale Python applied ML product company "
    "learning to rank XGBoost LightGBM neural ranking cross-encoder bi-encoder "
    "information retrieval hybrid search dense retrieval NLP natural language "
    "recommendation engine collaborative filtering personalization "
    "MLOps model serving model training feature engineering"
)

# ---- HyRe: Hypothetical Resume Embedding (ConFit v2, arXiv 2502.12361) ----
# Instead of embedding a keyword BAG (which embeds poorly against narrative
# profiles), we embed hypothetical IDEAL-CANDIDATE profiles written in the same
# headline+summary prose style as the corpus, and match candidates to the best
# (max) archetype. Validated on the independent gold set (eval/test_hyre_gold.py):
# blending 15% HyRe into the LTR ensemble raises the honest composite 0.868->0.877
# and NDCG@10 0.778->0.794, where the old keyword-bag query (JD_QUERY) HURT.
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

# Blend weight for the HyRe semantic signal (rest goes to the LTR ensemble).
# After fixing the demonstrated-work labels + retraining, the LTR alone reaches
# gold composite 0.884; a light 10% HyRe blend is within noise on composite
# (0.883) but lifts full-spectrum Spearman (+0.894 -> ~0.92) and hedges against
# the hidden set's plain-language candidates our structured features may miss.
W_HYRE = 0.10

# ---- Scoring weights (fallback if no LTR model) ----
W_EVIDENCE  = 0.55
W_COSINE    = 0.20
W_BM25      = 0.10
W_COMPANY   = 0.10
W_TRAJECTORY = 0.05


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='./data/candidates.jsonl')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--out', default='./submission.csv')
    parser.add_argument('--jd', default='./docs/job_description.txt',
                        help='Job description to rank against (any JD — the engine '
                             'derives HyRe profiles, location policy & gates from it)')
    parser.add_argument('--top-k', type=int, default=100)
    args = parser.parse_args()

    arts = Path(args.artifacts)

    # ------------------------------------------------------------------ #
    # 0. Deep job understanding — derive the scoring spec from the JD     #
    #    (offline; no LLM/network). Makes the engine general across JDs;  #
    #    on the released JD it reproduces the gold-validated gates.       #
    # ------------------------------------------------------------------ #
    from src.jd_spec import parse_jd
    jd_spec = None
    try:
        jd_spec = parse_jd(Path(args.jd).read_text(encoding='utf-8'))
        print(f"JD understood: {jd_spec.role_title} | YOE {jd_spec.yoe_min:.0f}-"
              f"{jd_spec.yoe_max:.0f} | country={jd_spec.country} "
              f"visa_sponsor={jd_spec.visa_sponsorship} | must-haves={jd_spec.must_haves}")
    except Exception as e:
        print(f"JD parse failed ({e}); falling back to built-in Senior-AI-Engineer config")
    hyre_profiles = jd_spec.hyre_profiles if jd_spec else HYRE_PROFILES

    # ------------------------------------------------------------------ #
    # 1. Load precomputed artifacts                                        #
    # ------------------------------------------------------------------ #
    print("Loading artifacts...")
    t1 = time.time()

    with open(arts / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(arts / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)

    evidence_scores   = np.load(arts / 'evidence_scores.npy')
    behavioral_mults  = np.load(arts / 'behavioral_mults.npy')
    honeypot_flags    = np.load(arts / 'honeypot_flags.npy')
    company_scores    = np.load(arts / 'company_scores.npy') \
                        if (arts / 'company_scores.npy').exists() \
                        else np.full(len(candidate_ids), 0.5, dtype=np.float32)
    trajectory_scores = np.load(arts / 'trajectory_scores.npy') \
                        if (arts / 'trajectory_scores.npy').exists() \
                        else np.full(len(candidate_ids), 0.5, dtype=np.float32)
    # Claim-vs-evidence authenticity penalty (fake-experience detection)
    authenticity_mult = np.load(arts / 'authenticity_mult.npy') \
                        if (arts / 'authenticity_mult.npy').exists() \
                        else np.ones(len(candidate_ids), dtype=np.float32)
    authenticity_flags = []
    if (arts / 'authenticity_flags.pkl').exists():
        with open(arts / 'authenticity_flags.pkl', 'rb') as f:
            authenticity_flags = pickle.load(f)

    N = len(candidate_ids)
    print(f"  Loaded {N:,} candidates in {time.time()-t1:.1f}s")
    print(f"  Honeypots: {honeypot_flags.sum()}")
    print(f"  High evidence (>0.3): {(evidence_scores > 0.3).sum():,}")

    # ------------------------------------------------------------------ #
    # 2. LTR ensemble (XGBoost + LightGBM)                               #
    # ------------------------------------------------------------------ #
    ltr_scores = None
    fm_path = arts / 'feature_matrix.npy'
    xgb_path = arts / 'ltr_model.json'
    lgb_path = arts / 'lgb_model.txt'

    if fm_path.exists():
        X = np.load(fm_path)

        from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict

        xgb_model = load_ltr_model(str(xgb_path)) if xgb_path.exists() else None
        lgb_model = load_lgb_model(str(lgb_path)) if lgb_path.exists() else None

        # NOTE: We measured (eval/compare_ensembles.py) that the neural ranker and
        # RRF fusion both slightly REDUCE NDCG@50 vs a plain XGBoost+LightGBM
        # weighted average. We ship the proven-best config: XGB+LGB weighted avg.
        # (neural_ranker.pkl is kept on disk as a tested artifact, not used here.)
        if xgb_model is not None or lgb_model is not None:
            print(f"LTR ensemble (weighted avg): XGBoost={'yes' if xgb_model else 'no'}, "
                  f"LightGBM={'yes' if lgb_model else 'no'}")
            ltr_raw = ensemble_predict(xgb_model, lgb_model, X)
            mn, mx = ltr_raw.min(), ltr_raw.max()
            if mx > mn:
                ltr_scores = (ltr_raw - mn) / (mx - mn)
            print(f"  LTR scores: min={ltr_scores.min():.3f} max={ltr_scores.max():.3f}")

    # ------------------------------------------------------------------ #
    # 3. Cross-encoder scores (precomputed)                               #
    # ------------------------------------------------------------------ #
    ce_scores = None
    ce_path = arts / 'ce_scores.npy'
    if ce_path.exists():
        ce_scores = np.load(ce_path)
        n_scored = (ce_scores > 0).sum()
        print(f"Cross-encoder: {n_scored:,} candidates scored")

    # ------------------------------------------------------------------ #
    # 4. BM25 recall (lexical exact-match signal)                        #
    # ------------------------------------------------------------------ #
    bm25_scores = None
    bm25_path = arts / 'bm25_index.pkl'
    if bm25_path.exists():
        print("Querying BM25 index...")
        t2 = time.time()
        from src.bm25_recall import load_bm25_index, bm25_query, normalize_scores
        bm25 = load_bm25_index(str(bm25_path))
        if bm25 is not None:
            raw_bm25 = bm25_query(bm25)
            bm25_scores = normalize_scores(raw_bm25)
            print(f"  BM25 done in {time.time()-t2:.1f}s")

    # ------------------------------------------------------------------ #
    # 5. Semantic similarity (dense retrieval or TF-IDF fallback)        #
    # ------------------------------------------------------------------ #
    cosine_sim_norm = None
    emb_path = arts / 'embeddings.npy'
    tfidf_path = arts / 'tfidf_scores.npy'

    if emb_path.exists():
        print("Loading BGE-small embeddings and encoding HyRe ideal-candidate profiles...")
        t3 = time.time()
        embeddings = np.load(emb_path)

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(arts / 'bge-small'), local_files_only=True)
        # HyRe: encode the JD-derived ideal-candidate profiles, match to BEST archetype
        hyre_vecs = model.encode(hyre_profiles, normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)
        cosine_sim = (embeddings @ hyre_vecs.T).max(axis=1)   # (N,) best archetype
        # min-max normalize to [0,1] (matches the gold-validated blend)
        mn, mx = cosine_sim.min(), cosine_sim.max()
        cosine_sim_norm = ((cosine_sim - mn) / (mx - mn + 1e-12)).astype(np.float32)
        print(f"  HyRe semantic similarity done in {time.time()-t3:.1f}s")

    elif tfidf_path.exists():
        print("Loading TF-IDF similarity (BGE fallback)...")
        raw = np.load(tfidf_path)
        # Normalize to [0, 1]
        mn, mx = raw.min(), raw.max()
        if mx > mn:
            cosine_sim_norm = (raw - mn) / (mx - mn)
        else:
            cosine_sim_norm = np.full_like(raw, 0.5)
        cosine_sim_norm = cosine_sim_norm.astype(np.float32)
        print(f"  TF-IDF similarity loaded (max={raw.max():.4f})")
    else:
        print("INFO: No semantic signal found (run precompute_tfidf.py)")

    # ------------------------------------------------------------------ #
    # 6. Combine all signals                                              #
    # ------------------------------------------------------------------ #
    # Weight hierarchy:
    #   LTR ensemble  — learned optimal weights (dominant)
    #   Cross-encoder — human-judgment proxy (major boost for top-K)
    #   BM25          — lexical recall safety net
    #   Cosine        — semantic recall for paraphrase candidates
    #   Behavioral    — availability gate (multiplicative)

    if ltr_scores is not None:
        # LTR ensemble is the dominant signal. We blend in a small amount of HyRe
        # semantic similarity. NOTE: the earlier "pure LTR is best" conclusion was
        # measured against CIRCULAR consensus labels (which agree with independent
        # human-style judgment only ~55% of the time). Re-measured on the INDEPENDENT
        # gold set (eval/gold_eval.py, eval/test_hyre_gold.py), a 15% HyRe blend
        # raises the honest composite 0.868->0.877 and NDCG@10 0.778->0.794 by
        # rescuing plain-language strong candidates the sparse features under-score.
        if cosine_sim_norm is not None:
            combined = (1.0 - W_HYRE) * ltr_scores + W_HYRE * cosine_sim_norm
            print(f"  LTR ensemble {1.0-W_HYRE:.2f} + HyRe semantic {W_HYRE:.2f} "
                  f"(gold-validated blend)")
        else:
            combined = ltr_scores.copy()
            print(f"  Using pure LTR ensemble (no semantic signal available)")

        # Cross-encoder rerank stage (ConFit-v3 style): for the top-K candidates the
        # CE scored offline, blend its relevance judgment in lightly. Re-validated on
        # the INDEPENDENT gold set: a 20% blend (where scored) improves rank
        # correlation (Spearman +0.898 -> +0.92) at neutral composite; >=50% hurts.
        if ce_scores is not None and (ce_scores > 0).any():
            ce_mask = ce_scores > 0
            ce_vals = ce_scores[ce_mask]
            mn, mx = ce_vals.min(), ce_vals.max()
            if mx > mn:
                ce_norm = np.zeros_like(combined)
                ce_norm[ce_mask] = (ce_scores[ce_mask] - mn) / (mx - mn)
                W_CE = 0.20
                combined = np.where(ce_mask,
                                    (1.0 - W_CE) * combined + W_CE * ce_norm,
                                    combined)
                print(f"  Cross-encoder rerank: {int(ce_mask.sum()):,} top candidates "
                      f"blended at {W_CE:.0%}")

    else:
        # Fallback: interpretable weighted sum
        print("INFO: No LTR model — using hand-tuned weights")
        combined = W_EVIDENCE * evidence_scores

        if cosine_sim_norm is not None:
            combined += W_COSINE * cosine_sim_norm
        else:
            combined += W_COSINE * 0.5

        if bm25_scores is not None:
            combined += W_BM25 * bm25_scores
        else:
            combined += W_BM25 * 0.3

        co_norm = np.clip((company_scores - 0.1) / 0.8, 0, 1)
        tr_norm = trajectory_scores
        combined += W_COMPANY * co_norm + W_TRAJECTORY * tr_norm

    # Apply behavioral gate multiplicatively
    combined = combined * behavioral_mults

    # ------------------------------------------------------------------ #
    # 6b. Location-fit gate (multiplicative)                              #
    #     The JD is a Pune/Noida hybrid role with NO visa sponsorship and #
    #     "outside India: case-by-case". A domain-elite candidate based   #
    #     abroad who won't relocate is, for THIS role, a weak fit — and   #
    #     was polluting the top-10 (e.g. a London Flipkart MLE at #5).    #
    #     Validated on the independent gold set: this gate lifts the      #
    #     honest composite 0.884 -> 0.910 and NDCG@10 0.801 -> 0.847,     #
    #     while in-India candidates are untouched.                        #
    # ------------------------------------------------------------------ #
    location_mults = np.ones(N, dtype=np.float32)
    if jd_spec is not None:
        # location policy derived from the JD (country, visa-sponsorship stance)
        for i in range(N):
            f = all_features[i]
            location_mults[i] = jd_spec.location_mult(
                f.get('in_india', False), f.get('willing_to_relocate', False),
                f.get('in_target_city', False))
    else:
        for i in range(N):
            f = all_features[i]
            if not f.get('in_india', False):
                location_mults[i] = 0.80 if f.get('willing_to_relocate', False) else 0.50
    combined = combined * location_mults
    print(f"  Location gate: {(location_mults < 1.0).sum():,} candidates down-weighted "
          f"(JD country={jd_spec.country if jd_spec else 'india'})")

    # ------------------------------------------------------------------ #
    # 6c. Authenticity gate — penalise claims unsupported by evidence     #
    #     (fake-experience detection). Validated on the gold set: 0/40    #
    #     genuine tier-4/5 penalised, ~20% of tier-0 fakes down-weighted; #
    #     composite unchanged but a safety net for harder hidden fakes.   #
    # ------------------------------------------------------------------ #
    combined = combined * authenticity_mult
    print(f"  Authenticity gate: {(authenticity_mult < 0.8).sum():,} candidates "
          f"penalised for unsupported claims")

    # ------------------------------------------------------------------ #
    # 7. Kill honeypots                                                   #
    # ------------------------------------------------------------------ #
    combined[honeypot_flags] = 0.0

    # ------------------------------------------------------------------ #
    # 8. Sort with tie-break (score desc, candidate_id asc)              #
    # ------------------------------------------------------------------ #
    print(f"Selecting top {args.top_k}...")
    rounded = np.round(combined, 4)
    sort_keys = [(-rounded[i], candidate_ids[i]) for i in range(N)]
    ranked_indices = sorted(range(N), key=lambda i: sort_keys[i])

    # ------------------------------------------------------------------ #
    # 8b. Listwise sliding-window re-ranking (ConFit v3 technique)        #
    #     Reorders the top candidates via pairwise comparison. Validated  #
    #     (eval/test_listwise.py) to improve NDCG@50 on BOTH consensus    #
    #     and independent rules labels at passes=2. Falls back to         #
    #     pointwise order if the pairwise model isn't present.            #
    # ------------------------------------------------------------------ #
    pairwise_path = arts / 'pairwise_model.json'
    if pairwise_path.exists() and ltr_scores is not None and len(ranked_indices) >= args.top_k:
        try:
            from src.listwise_rerank import load_pairwise_model, sliding_window_rerank
            pw_model = load_pairwise_model(str(pairwise_path))
            if pw_model is not None:
                rerank_pool = ranked_indices[:200]   # rerank within pointwise top-200
                print(f"  Listwise rerank (top {len(rerank_pool)}, window=4, passes=2)...")
                reordered_pool = sliding_window_rerank(rerank_pool, X, pw_model,
                                                       window=4, passes=2)
                ranked_indices = reordered_pool + ranked_indices[200:]
        except Exception as e:
            print(f"  Listwise rerank skipped ({e})")

    top_indices = ranked_indices[:args.top_k]

    # Re-assign scores to guarantee monotonic non-increasing with the (possibly
    # reranked) order, as required by the spec. We map the sorted pointwise
    # scores of the top-K onto the final positions: position k gets the k-th
    # largest pointwise score. Local rerank swaps preserve near-identical scores.
    top_pointwise = sorted((float(combined[i]) for i in top_indices), reverse=True)
    final_scores = {idx: top_pointwise[pos] for pos, idx in enumerate(top_indices)}

    # Emit in the spec's required order: score descending, ties broken by
    # candidate_id ASCENDING. The listwise rerank can leave two adjacent positions
    # with equal rounded scores; this final sort guarantees the validator's
    # tie-break rule while preserving the rerank order for all distinct scores.
    emit_order = sorted(top_indices,
                        key=lambda i: (-round(final_scores[i], 4), candidate_ids[i]))

    top_rounded = [round(final_scores[i], 4) for i in emit_order]
    assert all(top_rounded[i] >= top_rounded[i+1]
               for i in range(len(top_rounded)-1)), "Score ordering violated!"

    print(f"  Top score: {top_rounded[0]:.4f}, rank-{args.top_k} score: {top_rounded[-1]:.4f}")

    # ------------------------------------------------------------------ #
    # 9. Generate reasoning and write CSV                                 #
    # ------------------------------------------------------------------ #
    print("Generating reasoning and writing CSV...")
    rows = []
    for rank_pos, idx in enumerate(emit_order, start=1):
        cid = candidate_ids[idx]
        score = float(final_scores[idx])
        feats = all_features[idx]
        beh = float(behavioral_mults[idx])
        ev = float(evidence_scores[idx])
        csim = float(cosine_sim_norm[idx]) if cosine_sim_norm is not None else 0.5
        co = float(company_scores[idx])
        tr = float(trajectory_scores[idx])

        reasoning = generate_reasoning(feats, ev, beh, rank_pos, csim, co, tr)
        # surface any authenticity concern (rare in the top-100 since penalised)
        if authenticity_flags and idx < len(authenticity_flags) and authenticity_flags[idx]:
            reasoning += f" Authenticity note: {authenticity_flags[idx][0]}."

        rows.append({
            'candidate_id': cid,
            'rank': rank_pos,
            'score': round(score, 4),
            'reasoning': reasoning,
        })

    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.time() - t0
    honeypots_in_top = sum(1 for idx in top_indices if honeypot_flags[idx])
    print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.2f} min)")
    print(f"Honeypots in top {args.top_k}: {honeypots_in_top}")
    print(f"Output: {args.out}")

    if elapsed > 300:
        print("WARNING: runtime exceeded 5 minutes!")


if __name__ == '__main__':
    main()
