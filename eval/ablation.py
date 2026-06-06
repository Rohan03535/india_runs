"""
ablation.py — Full ablation study comparing all pipeline components.

v2: Added cross-encoder and LightGBM ensemble configurations.

Usage:
    python eval/ablation.py --labels ./eval/labels_auto.json
    python eval/ablation.py --labels ./eval/labels_balanced.json --top-k 50

Output table columns: NDCG@10, NDCG@50, MAP, P@10, Composite
"""

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

ARTS = Path('./artifacts')


def dcg(gains, k):
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked_ids, labels, k):
    gains = [labels.get(cid, 0) for cid in ranked_ids[:k]]
    ideal = sorted(labels.values(), reverse=True)
    idcg = dcg(ideal, k)
    return dcg(gains, k) / idcg if idcg > 0 else 0.0


def map_score(ranked_ids, labels, threshold=3):
    n_rel = 0
    cum_prec = 0.0
    for i, cid in enumerate(ranked_ids, 1):
        if labels.get(cid, 0) >= threshold:
            n_rel += 1
            cum_prec += n_rel / i
    total = sum(1 for t in labels.values() if t >= threshold)
    return cum_prec / total if total > 0 else 0.0


def p_at_k(ranked_ids, labels, k, threshold=3):
    return sum(1 for cid in ranked_ids[:k] if labels.get(cid, 0) >= threshold) / k


def tier5_recall(ranked_ids, labels, k=100):
    """Fraction of tier-5 candidates found in top-K."""
    all_5 = [cid for cid, t in labels.items() if t == 5]
    if not all_5:
        return 0.0
    found = sum(1 for cid in ranked_ids[:k] if cid in set(all_5))
    return found / len(all_5)


def composite(n10, n50, m, p10):
    return 0.50 * n10 + 0.30 * n50 + 0.15 * m + 0.05 * p10


def top100_ids(scores, cand_ids, honeypot_flags=None):
    if honeypot_flags is not None:
        scores = scores.copy()
        scores[honeypot_flags] = -np.inf
    rounded = np.round(scores, 4)
    sort_keys = [(-rounded[i], cand_ids[i]) for i in range(len(cand_ids))]
    ranked = sorted(range(len(cand_ids)), key=lambda i: sort_keys[i])
    return [cand_ids[i] for i in ranked[:100]]


def evaluate(ranked_ids, labels):
    n10 = ndcg_at_k(ranked_ids, labels, 10)
    n50 = ndcg_at_k(ranked_ids, labels, 50)
    m = map_score(ranked_ids, labels)
    p10 = p_at_k(ranked_ids, labels, 10)
    comp = composite(n10, n50, m, p10)
    t5r = tier5_recall(ranked_ids, labels)
    return n10, n50, m, p10, comp, t5r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', default='./eval/labels_auto.json')
    parser.add_argument('--top-k', type=int, default=100)
    args = parser.parse_args()

    with open(args.labels) as f:
        raw_labels = json.load(f)
    labels = {k: int(v) for k, v in raw_labels.items()}
    print(f"Labels: {len(labels):,} candidates")
    from collections import Counter
    dist = Counter(labels.values())
    for t in sorted(dist, reverse=True):
        print(f"  Tier {t}: {dist[t]:,}")

    # Load all artifacts
    with open(ARTS / 'candidate_ids.pkl', 'rb') as f:
        cand_ids = pickle.load(f)
    ev = np.load(ARTS / 'evidence_scores.npy')
    beh = np.load(ARTS / 'behavioral_mults.npy')
    hp = np.load(ARTS / 'honeypot_flags.npy')

    co = np.load(ARTS / 'company_scores.npy') \
        if (ARTS / 'company_scores.npy').exists() \
        else np.full(len(cand_ids), 0.5)
    tr = np.load(ARTS / 'trajectory_scores.npy') \
        if (ARTS / 'trajectory_scores.npy').exists() \
        else np.full(len(cand_ids), 0.5)
    X = np.load(ARTS / 'feature_matrix.npy') \
        if (ARTS / 'feature_matrix.npy').exists() else None

    # BM25
    bm25_scores = None
    if (ARTS / 'bm25_index.pkl').exists():
        try:
            from src.bm25_recall import load_bm25_index, bm25_query, normalize_scores
            bm25 = load_bm25_index(str(ARTS / 'bm25_index.pkl'))
            if bm25:
                bm25_scores = normalize_scores(bm25_query(bm25))
        except Exception as e:
            print(f"BM25 load failed: {e}")

    # TF-IDF fallback (fast semantic signal)
    tfidf_norm = None
    if (ARTS / 'tfidf_scores.npy').exists():
        raw = np.load(ARTS / 'tfidf_scores.npy')
        mn, mx = raw.min(), raw.max()
        if mx > mn:
            tfidf_norm = ((raw - mn) / (mx - mn)).astype(np.float32)

    # Embeddings (BGE-small, if available)
    cosine_norm = None
    if (ARTS / 'embeddings.npy').exists():
        try:
            from rank import JD_QUERY
            from sentence_transformers import SentenceTransformer
            embeddings = np.load(ARTS / 'embeddings.npy')
            model = SentenceTransformer(str(ARTS / 'bge-small'), local_files_only=True)
            jd_vec = model.encode([JD_QUERY], normalize_embeddings=True,
                                  convert_to_numpy=True)[0]
            cosine_norm = ((embeddings @ jd_vec + 1) / 2).astype(np.float32)
        except Exception as e:
            print(f"Embedding load failed: {e}")

    # LTR scores
    xgb_norm = None
    lgb_norm = None
    ltr_norm = None
    if X is not None:
        from src.ltr import load_ltr_model, load_lgb_model, ensemble_predict

        xgb_m = load_ltr_model(str(ARTS / 'ltr_model.json'))
        if xgb_m:
            raw = xgb_m.predict(X)
            xgb_norm = ((raw - raw.min()) / (raw.max() - raw.min())).astype(np.float32)

        lgb_m = load_lgb_model(str(ARTS / 'lgb_model.txt'))
        if lgb_m:
            raw = lgb_m.predict(X).astype(np.float32)
            lgb_norm = ((raw - raw.min()) / (raw.max() - raw.min())).astype(np.float32)

        if xgb_norm is not None or lgb_norm is not None:
            ltr_norm = ensemble_predict(xgb_m, lgb_m, X)

    # Cross-encoder scores
    ce_norm = None
    if (ARTS / 'ce_scores.npy').exists():
        ce_raw = np.load(ARTS / 'ce_scores.npy')
        # CE is 0 for unscored candidates; normalize non-zero
        n_scored = (ce_raw > 0).sum()
        if n_scored > 0:
            ce_norm = ce_raw
            print(f"Cross-encoder: {n_scored:,} candidates scored")

    # ---- Build all configurations ----
    configs = []
    co_norm_v = np.clip((co - 0.1) / 0.8, 0, 1)

    # 1. TF-IDF similarity (fast baseline)
    if tfidf_norm is not None:
        configs.append(("1. TF-IDF similarity (fast semantic baseline)", tfidf_norm))

    # 1b. Cosine only (naive baseline if embeddings available)
    if cosine_norm is not None:
        configs.append(("1b. BGE-small cosine similarity (naive baseline)", cosine_norm))

    # 2. Evidence only
    configs.append(("2. Evidence score only", ev))

    # 3. Evidence + behavioral
    configs.append(("3. Evidence × behavioral", ev * beh))

    # 4. Evidence + company + trajectory
    configs.append(("4. Evidence + company + trajectory",
                    (0.85 * ev + 0.10 * co_norm_v + 0.05 * tr) * beh))

    # 5. BM25 + evidence
    if bm25_scores is not None:
        configs.append(("5. BM25 + Evidence (no embedding)",
                        (0.70 * ev + 0.20 * bm25_scores + 0.10 * co_norm_v) * beh))

    # 6. XGBoost LTR only
    if xgb_norm is not None:
        configs.append(("6. XGBoost LambdaMART (single model)", xgb_norm * beh))

    # 7. LightGBM LTR only
    if lgb_norm is not None:
        configs.append(("7. LightGBM LambdaMART (single model)", lgb_norm * beh))

    # 8. LTR ensemble (XGBoost + LightGBM)
    if ltr_norm is not None and lgb_norm is not None and xgb_norm is not None:
        configs.append(("8. LTR Ensemble (XGBoost+LightGBM)", ltr_norm * beh))

    # 9. LTR ensemble + BM25
    if ltr_norm is not None and bm25_scores is not None:
        configs.append(("9. LTR Ensemble + BM25",
                        (0.88 * ltr_norm + 0.12 * bm25_scores) * beh))

    # 10. Cross-encoder only
    if ce_norm is not None:
        ce_fill = np.where(ce_norm > 0, ce_norm, ev * 0.3)
        configs.append(("10. Cross-encoder only (top 10K scored)", ce_fill * beh))

    # 11. LTR + cross-encoder (no embeddings)
    if ltr_norm is not None and ce_norm is not None:
        ce_fill = np.where(ce_norm > 0, ce_norm, 0.5)
        combo = 0.55 * ltr_norm + 0.35 * ce_fill
        if bm25_scores is not None:
            combo = 0.88 * combo + 0.12 * bm25_scores
        configs.append(("11. LTR Ensemble + Cross-encoder + BM25",
                        combo * beh))

    # 12. LTR + BGE + BM25 (no CE — best combo per ablation)
    if ltr_norm is not None and cosine_norm is not None and bm25_scores is not None:
        combo = 0.82 * ltr_norm + 0.10 * cosine_norm + 0.08 * bm25_scores
        configs.append(("12. LTR + BGE + BM25 (no CE, current best)",
                        combo * beh))

    # 13. Full hybrid (LTR + BGE + BM25 + CE as 5% tie-breaker)
    if ltr_norm is not None and cosine_norm is not None and ce_norm is not None:
        ce_fill = np.where(ce_norm > 0, ce_norm, 0.5)
        combo = 0.82 * ltr_norm + 0.10 * cosine_norm + 0.08 * bm25_scores \
                if bm25_scores is not None else 0.87 * ltr_norm + 0.13 * cosine_norm
        combo = 0.95 * combo + 0.05 * ce_fill
        configs.append(("13. LTR + BGE + BM25 + CE 5% tie-breaker (SUBMISSION)",
                        combo * beh))

    # ---- Evaluate all ----
    best_comp = max(
        composite(*evaluate(top100_ids(s, cand_ids, hp)[:4], labels)[:4])
        for _, s in configs
    ) if configs else 0

    print(f"\n{'Config':<52} {'NDCG@10':>8} {'NDCG@50':>8} {'MAP':>7} {'P@10':>6} {'Composite':>10} {'T5-Recall':>10}")
    print("-" * 112)

    results = []
    for name, scores in configs:
        ranked = top100_ids(scores, cand_ids, hp)
        n10, n50, m, p10, comp, t5r = evaluate(ranked, labels)
        results.append((name, n10, n50, m, p10, comp, t5r))
        marker = " *** BEST" if abs(comp - best_comp) < 1e-6 else ""
        print(f"{name:<52} {n10:>8.4f} {n50:>8.4f} {m:>7.4f} {p10:>6.4f} {comp:>10.4f} {t5r:>10.4f}{marker}")

    print(f"\nNotes:")
    print(f"  - Scores computed against {'auto' if 'auto' in args.labels else 'balanced'} labels")
    print(f"  - Honeypots excluded in all configs")
    print(f"  - T5-Recall = fraction of tier-5 candidates appearing in top-100")
    print(f"  - Labels: {len(labels):,} total, "
          f"{dist.get(5,0)} tier-5, {dist.get(4,0)} tier-4, {dist.get(3,0)} tier-3")
    print(f"\nAvailable artifacts:")
    for art in ['ltr_model.json', 'lgb_model.txt', 'ce_scores.npy', 'embeddings.npy',
                'bm25_index.pkl', 'feature_matrix.npy']:
        exists = (ARTS / art).exists()
        print(f"  {'OK' if exists else 'MISSING'} {art}")


if __name__ == '__main__':
    main()
