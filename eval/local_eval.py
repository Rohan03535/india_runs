"""
Offline evaluation harness.

Since there's no live leaderboard (3-submission cap), we must validate locally.

Usage:
    # Label a sample of candidates manually
    python eval/local_eval.py --mode label --candidates ./data/candidates.jsonl \
        --output ./eval/labels.json

    # Evaluate a submission against your labels
    python eval/local_eval.py --mode score --submission ./submission.csv \
        --labels ./eval/labels.json

    # Run ablation (compare configs)
    python eval/local_eval.py --mode ablation --candidates ./data/candidates.jsonl \
        --labels ./eval/labels.json --artifacts ./artifacts

Label tiers (matching ground truth):
  5 — perfect fit: 5-9yr applied ML at product co, shipped ranking/search/recsys,
      has eval framework evidence, pre-LLM ML, India/relocating, active
  4 — strong: one soft gap (notice period, location needs relocation, slightly outside band)
  3 — relevant: ML/IR/backend-with-ML at product co, missing one must-have
       *** tier 3+ = "relevant" for P@10 ***
  2 — adjacent: general SWE at product co, or ML at services co
  1 — weak: non-ML technical, keyword-stuffer with wrong career
  0 — disqualified: non-tech roles, consulting-only, honeypots, CV/speech-only
"""

import argparse
import json
import csv
import sys
import math
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# NDCG implementation (matches the competition rubric)
# ---------------------------------------------------------------------------

def dcg(gains, k):
    """Discounted Cumulative Gain at k."""
    gains_at_k = gains[:k]
    return sum(
        (2**g - 1) / math.log2(i + 2)
        for i, g in enumerate(gains_at_k)
    )


def ndcg_at_k(predicted_ids: List[str], labels: Dict[str, int], k: int) -> float:
    """
    NDCG@k for a ranked list.
    predicted_ids: candidate IDs in rank order (rank 1 first)
    labels: dict of candidate_id → relevance tier (0-5)
    k: cutoff
    """
    predicted_gains = [labels.get(cid, 0) for cid in predicted_ids[:k]]
    ideal_gains = sorted(labels.values(), reverse=True)

    ideal_dcg = dcg(ideal_gains, k)
    if ideal_dcg == 0:
        return 0.0
    return dcg(predicted_gains, k) / ideal_dcg


def average_precision(predicted_ids: List[str], labels: Dict[str, int],
                      relevant_threshold: int = 3) -> float:
    """Mean Average Precision (MAP) with relevance threshold."""
    n_relevant = 0
    cumulative_precision = 0.0
    for i, cid in enumerate(predicted_ids, start=1):
        tier = labels.get(cid, 0)
        if tier >= relevant_threshold:
            n_relevant += 1
            cumulative_precision += n_relevant / i
    total_relevant = sum(1 for t in labels.values() if t >= relevant_threshold)
    if total_relevant == 0:
        return 0.0
    return cumulative_precision / total_relevant


def precision_at_k(predicted_ids: List[str], labels: Dict[str, int],
                   k: int, threshold: int = 3) -> float:
    """Fraction of top-k that are "relevant" (tier >= threshold)."""
    top_k = predicted_ids[:k]
    relevant = sum(1 for cid in top_k if labels.get(cid, 0) >= threshold)
    return relevant / k if k > 0 else 0.0


def composite_score(ndcg10, ndcg50, map_score, p10):
    """Competition's composite metric."""
    return 0.50 * ndcg10 + 0.30 * ndcg50 + 0.15 * map_score + 0.05 * p10


# ---------------------------------------------------------------------------
# Labeling mode
# ---------------------------------------------------------------------------

TIER_DESCRIPTIONS = {
    5: "Perfect fit: 5-9yr applied ML at product co, shipped ranking/search/recsys, "
       "eval framework evidence, pre-LLM ML, India/relocating, active",
    4: "Strong: one soft gap (notice period, location, slightly outside band)",
    3: "Relevant: ML/IR/backend-ML at product co, missing one must-have [counts for P@10]",
    2: "Adjacent: general SWE at product co, or ML at IT services co",
    1: "Weak: non-ML technical, keyword stuffer with wrong career",
    0: "Disqualified: non-tech roles, consulting-only, honeypots, CV/speech-only",
}


def label_candidates(candidates_path: str, output_path: str,
                     existing_labels: Optional[Dict] = None, n_sample: int = 200):
    """Interactive labeling session."""
    import random
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.features import extract_features
    from src.scorer import compute_evidence_score

    with open(candidates_path) as f:
        all_cands = [json.loads(l) for l in f if l.strip()]

    labels = existing_labels or {}

    # Prioritize candidates with high evidence scores (stratified sample)
    features_list = []
    for c in all_cands:
        feats = extract_features(c)
        ev = compute_evidence_score(feats)
        features_list.append((c, feats, ev))

    # Sort by evidence score descending, take stratified sample
    features_list.sort(key=lambda x: x[2], reverse=True)
    to_label = [x for x in features_list if x[0]['candidate_id'] not in labels]

    # Stratified: top 50 by evidence, random 50 from middle, random 50 from bottom
    top_50 = to_label[:50]
    mid_band = to_label[50:len(to_label)//2]
    bottom = to_label[len(to_label)//2:]
    sample = (top_50 +
              random.sample(mid_band, min(75, len(mid_band))) +
              random.sample(bottom, min(75, len(bottom))))
    sample = sample[:n_sample]

    print(f"\nLabeling {len(sample)} candidates")
    print("Tier guide:")
    for tier, desc in sorted(TIER_DESCRIPTIONS.items(), reverse=True):
        print(f"  {tier}: {desc}")
    print("\nEnter tier (0-5) or 's' to skip, 'q' to quit and save\n")

    try:
        for cand, feats, ev in sample:
            cid = cand['candidate_id']
            profile = cand['profile']
            title = profile.get('current_title', '?')
            company = profile.get('current_company', '?')
            yoe = profile.get('years_of_experience', 0)
            loc = profile.get('location', '?')
            summary = profile.get('summary', '')[:200]

            # Show key signals
            signals = []
            for sig, label in [
                ('has_ranking', 'ranking'), ('has_retrieval', 'retrieval'),
                ('has_recsys', 'recsys'), ('has_embeddings', 'embeddings'),
                ('has_eval_fw', 'eval_fw'), ('has_prod_deploy', 'prod_deploy'),
                ('services_only', 'SERVICES_ONLY'), ('is_fundamentally_nontech', 'NON_TECH'),
            ]:
                if feats.get(sig):
                    signals.append(label)

            print(f"\n{'='*70}")
            print(f"ID: {cid}  |  {yoe:.0f}yr {title} @ {company}  |  {loc}")
            print(f"Signals: {', '.join(signals) if signals else 'none'}")
            print(f"Evidence score: {ev:.3f}")
            print(f"Summary: {summary}...")
            if feats.get('domain_quotes'):
                print(f"Quote: \"{feats['domain_quotes'][0][:120]}\"")

            while True:
                inp = input("Tier (0-5) / s=skip / q=quit: ").strip().lower()
                if inp == 'q':
                    break
                if inp == 's':
                    break
                if inp in ('0', '1', '2', '3', '4', '5'):
                    labels[cid] = int(inp)
                    break
                print("  Invalid — enter 0-5, s, or q")
            else:
                break

    except KeyboardInterrupt:
        print("\nInterrupted, saving...")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(labels, f, indent=2)
    print(f"\nSaved {len(labels)} labels to {output_path}")
    _print_label_distribution(labels)


def _print_label_distribution(labels):
    from collections import Counter
    dist = Counter(labels.values())
    print("\nLabel distribution:")
    for tier in sorted(dist.keys(), reverse=True):
        print(f"  Tier {tier}: {dist[tier]}")


# ---------------------------------------------------------------------------
# Scoring mode
# ---------------------------------------------------------------------------

def score_submission(submission_path: str, labels_path: str):
    """Compute metrics for a submission CSV against local labels."""
    with open(labels_path) as f:
        labels = json.load(f)
    # JSON keys are strings, values are ints
    labels = {k: int(v) for k, v in labels.items()}

    ranked_ids = []
    with open(submission_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in sorted(reader, key=lambda r: int(r['rank'])):
            ranked_ids.append(row['candidate_id'])

    if not ranked_ids:
        print("ERROR: No rows in submission")
        return

    n10 = ndcg_at_k(ranked_ids, labels, 10)
    n50 = ndcg_at_k(ranked_ids, labels, 50)
    map_s = average_precision(ranked_ids, labels)
    p10 = precision_at_k(ranked_ids, labels, 10)
    composite = composite_score(n10, n50, map_s, p10)

    print(f"\nSubmission: {submission_path}")
    print(f"Labels:     {labels_path} ({len(labels)} labeled candidates)")
    print(f"\nMetrics (weighted against label set):")
    print(f"  NDCG@10  = {n10:.4f}  (weight 0.50)")
    print(f"  NDCG@50  = {n50:.4f}  (weight 0.30)")
    print(f"  MAP      = {map_s:.4f}  (weight 0.15)")
    print(f"  P@10     = {p10:.4f}  (weight 0.05)")
    print(f"  Composite = {composite:.4f}")

    print(f"\nTop 10 candidates:")
    for i, cid in enumerate(ranked_ids[:10], 1):
        tier = labels.get(cid, '?')
        print(f"  #{i:2d}  {cid}  tier={tier}")


# ---------------------------------------------------------------------------
# Ablation mode
# ---------------------------------------------------------------------------

def run_ablation(candidates_path: str, labels_path: str, artifacts_path: str):
    """Compare NDCG for different scoring configurations."""
    import pickle
    import numpy as np
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent))

    with open(labels_path) as f:
        labels = {k: int(v) for k, v in json.load(f).items()}

    arts = Path(artifacts_path)
    with open(arts / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    evidence_scores = np.load(arts / 'evidence_scores.npy')
    behavioral_mults = np.load(arts / 'behavioral_mults.npy')
    honeypot_flags = np.load(arts / 'honeypot_flags.npy')
    embeddings = np.load(arts / 'embeddings.npy')

    # Load JD embedding
    from rank import JD_QUERY
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(arts / 'bge-small'), local_files_only=True)
    jd_vec = model.encode([JD_QUERY], normalize_embeddings=True, convert_to_numpy=True)[0]
    cosine_sim = (embeddings @ jd_vec + 1) / 2

    def get_ranked_ids(scores):
        scores_copy = scores.copy()
        scores_copy[honeypot_flags] = 0.0
        idxs = np.argsort(scores_copy)[::-1][:100]
        return [candidate_ids[i] for i in idxs]

    configs = [
        ("Cosine similarity only", cosine_sim),
        ("Evidence score only", evidence_scores),
        ("Evidence + behavioral", evidence_scores * behavioral_mults),
        ("Cosine + Evidence", 0.35 * cosine_sim + 0.65 * evidence_scores),
        ("Full (cosine+evidence+behavioral)", (0.65 * evidence_scores + 0.35 * cosine_sim) * behavioral_mults),
    ]

    print(f"\nAblation study ({len(labels)} labeled candidates)")
    print(f"{'Config':<45} {'NDCG@10':>8} {'NDCG@50':>8} {'MAP':>8} {'P@10':>6} {'Composite':>10}")
    print("-" * 90)
    for name, scores in configs:
        ranked_ids = get_ranked_ids(scores)
        n10 = ndcg_at_k(ranked_ids, labels, 10)
        n50 = ndcg_at_k(ranked_ids, labels, 50)
        map_s = average_precision(ranked_ids, labels)
        p10 = precision_at_k(ranked_ids, labels, 10)
        comp = composite_score(n10, n50, map_s, p10)
        print(f"{name:<45} {n10:>8.4f} {n50:>8.4f} {map_s:>8.4f} {p10:>6.4f} {comp:>10.4f}")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Offline evaluation for Redrob challenge')
    parser.add_argument('--mode', choices=['label', 'score', 'ablation'], required=True)
    parser.add_argument('--candidates', default='./data/candidates.jsonl')
    parser.add_argument('--labels', default='./eval/labels.json')
    parser.add_argument('--submission', default='./submission.csv')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--n-sample', type=int, default=200,
                        help='Number of candidates to label interactively')
    args = parser.parse_args()

    if args.mode == 'label':
        existing = {}
        if Path(args.labels).exists():
            with open(args.labels) as f:
                existing = json.load(f)
            print(f"Resuming: {len(existing)} labels already saved")
        label_candidates(args.candidates, args.labels, existing, args.n_sample)
    elif args.mode == 'score':
        score_submission(args.submission, args.labels)
    elif args.mode == 'ablation':
        run_ablation(args.candidates, args.labels, args.artifacts)


if __name__ == '__main__':
    main()
