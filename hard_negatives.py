"""
hard_negatives.py — Mine boundary cases to sharpen the decision boundary.

From person-job-fit literature (ConFit's runner-up hard-negative mining): the
hardest cases for a ranker are NOT the obvious tier-0s (a Marketing Manager) —
those are easy. The hard cases are the BOUNDARY:

  HARD NEGATIVES (look great on one axis, but are NOT a fit):
    - High semantic/keyword score but shallow domain evidence  → keyword stuffers
    - High pedigree (good company/school) but never shipped     → resume polish
    - Strong skills array but non-tech career title             → the JD's trap

  HARD POSITIVES (look mediocre on the surface, but ARE a fit):
    - Modest keywords but deep shipped evidence in prose        → the inversion case

Training explicitly on these boundary cases teaches the model the exact
decision surface the human labelers used — which is where NDCG is won or lost.

This adds mined hard negatives/positives to the consensus training set with
high sample weight, then we re-validate with cross_label_eval to confirm it
helps (not hurts).

Usage:
    python hard_negatives.py
    -> writes eval/labels_consensus_hn.json (consensus + mined boundary cases)
"""

import json
import pickle
import sys
from pathlib import Path
from collections import Counter

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')


def main():
    print("Loading artifacts...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    with open(ARTIFACTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)
    honeypot_flags = np.load(ARTIFACTS / 'honeypot_flags.npy')
    company_scores = np.load(ARTIFACTS / 'company_scores.npy')

    n = len(candidate_ids)
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}

    # Semantic + lexical signals (the "surface" signals that mislead naive rankers)
    semantic = np.full(n, 0.5, dtype=np.float32)
    if (ARTIFACTS / 'embeddings.npy').exists():
        from rank import JD_QUERY
        from sentence_transformers import SentenceTransformer
        emb = np.load(ARTIFACTS / 'embeddings.npy')
        model = SentenceTransformer(str(ARTIFACTS / 'bge-small'), local_files_only=True)
        jd = model.encode([JD_QUERY], normalize_embeddings=True, convert_to_numpy=True)[0]
        cos = emb @ jd
        semantic = ((cos - cos.min()) / (cos.max() - cos.min())).astype(np.float32)

    tfidf = np.full(n, 0.5, dtype=np.float32)
    if (ARTIFACTS / 'tfidf_scores.npy').exists():
        raw = np.load(ARTIFACTS / 'tfidf_scores.npy')
        tfidf = ((raw - raw.min()) / (raw.max() - raw.min())).astype(np.float32)

    # Surface score = how good they look to a NAIVE embed-and-sort ranker
    surface = 0.6 * semantic + 0.4 * tfidf

    # Load consensus labels (our ground-truth proxy)
    with open('./eval/labels_consensus.json') as f:
        consensus = {k: int(v) for k, v in json.load(f).items()}

    # ------------------------------------------------------------------ #
    # Mine HARD NEGATIVES: high surface score, but consensus says tier 0-1
    # These are exactly the keyword-stuffers / resume-polish traps.
    # ------------------------------------------------------------------ #
    surface_pct = np.argsort(np.argsort(surface)) / (n - 1)  # percentile

    hard_negatives = []
    for i in range(n):
        cid = candidate_ids[i]
        tier = consensus.get(cid, 0)
        feats = all_features[i]
        # High surface appeal (top 15%) but low consensus tier and shallow evidence
        if surface_pct[i] >= 0.85 and tier <= 1 and not honeypot_flags[i]:
            domain = feats.get('domain_count', 0)
            shipped = feats.get('shipped_domain', False)
            # Confirm it's genuinely shallow (the trap): looks good, isn't deep
            if domain <= 1 and not shipped:
                hard_negatives.append(cid)

    # ------------------------------------------------------------------ #
    # Mine HARD POSITIVES: modest surface score but deep shipped evidence
    # The inversion cases — great candidates a naive ranker would miss.
    # ------------------------------------------------------------------ #
    hard_positives = []
    for i in range(n):
        cid = candidate_ids[i]
        tier = consensus.get(cid, 0)
        feats = all_features[i]
        # Lower-middle surface appeal but strong real evidence + high consensus
        if surface_pct[i] <= 0.60 and tier >= 4:
            shipped = feats.get('shipped_domain', False)
            deep = (feats.get('ranking_depth', 0) + feats.get('eval_depth', 0)) >= 3
            if shipped or deep:
                hard_positives.append(cid)

    print(f"\nMined boundary cases:")
    print(f"  Hard negatives (high surface, low fit): {len(hard_negatives):,}")
    print(f"  Hard positives (low surface, high fit): {len(hard_positives):,}")

    # ------------------------------------------------------------------ #
    # Build augmented training set: consensus balanced + boundary cases
    # ------------------------------------------------------------------ #
    with open('./eval/labels_consensus_balanced.json') as f:
        balanced = {k: int(v) for k, v in json.load(f).items()}

    augmented = dict(balanced)
    # Add hard negatives as tier-0 (they should be at the bottom)
    import random
    random.seed(42)
    hn_sample = random.sample(hard_negatives, min(500, len(hard_negatives)))
    for cid in hn_sample:
        augmented[cid] = consensus.get(cid, 0)  # keep their consensus tier (0 or 1)
    # Add hard positives at their consensus tier (4 or 5)
    for cid in hard_positives:
        augmented[cid] = consensus.get(cid, 4)

    with open('./eval/labels_consensus_hn.json', 'w') as f:
        json.dump(augmented, f)

    # Save the boundary case IDs for sample-weighting at train time
    boundary = {
        'hard_negatives': hard_negatives,
        'hard_positives': hard_positives,
    }
    with open('./eval/boundary_cases.json', 'w') as f:
        json.dump(boundary, f)

    print(f"\nAugmented training set: {len(augmented):,} labels")
    print(f"  Tier dist: {dict(sorted(Counter(augmented.values()).items()))}")
    print(f"  (added {len(hn_sample)} hard negatives + {len(hard_positives)} hard positives)")
    print(f"\nSaved eval/labels_consensus_hn.json + eval/boundary_cases.json")
    print("Next: train on labels_consensus_hn and compare cross-label robustness")


if __name__ == '__main__':
    main()
