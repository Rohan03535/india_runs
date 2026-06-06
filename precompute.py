"""
Precompute script — run this ONCE (unlimited time, any machine).

Produces artifacts/ that the ranking step loads in <5 minutes:
  - candidate_ids.pkl          list[str] of 100K IDs
  - evidence_scores.npy        float32 (100K,) — rule-based scores
  - behavioral_mults.npy       float32 (100K,) — availability multiplier
  - honeypot_flags.npy         bool (100K,)
  - company_scores.npy         float32 (100K,) — company quality
  - trajectory_scores.npy      float32 (100K,) — career trajectory
  - feature_matrix.npy         float32 (100K, 22) — for LTR
  - features.pkl               list[dict] for reasoning
  - bm25_index.pkl             BM25 index for lexical recall
  - embeddings.npy             float32 (100K, 384) normalized
  - bge-small/                 local model weights

Usage:
    python precompute.py --candidates ./data/candidates.jsonl
    python precompute.py --skip-embed   # features + BM25 only
    python precompute.py --skip-ltr     # skip LTR training
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.features import extract_features
from src.honeypot import detect_honeypot
from src.behavioral import compute_behavioral_multiplier
from src.scorer import compute_evidence_score
from src.company_quality import score_career_company_quality
from src.trajectory import compute_trajectory_score
from src.ltr import build_feature_matrix


BATCH_SIZE = 256
MODEL_NAME = 'BAAI/bge-small-en-v1.5'
MAX_SEQ_LEN = 128   # Cap for speed on CPU


def load_candidates(path):
    candidates = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def build_truncated_prose(candidates):
    """Build headline+summary+first_desc (max ~800 chars) for embeddings."""
    prose = []
    for cand in candidates:
        profile = cand['profile']
        parts = []
        if profile.get('headline'):
            parts.append(profile['headline'])
        if profile.get('summary'):
            parts.append(profile['summary'][:400])
        history = cand.get('career_history', [])
        if history:
            desc = history[0].get('description', '')
            if desc:
                parts.append(desc[:300])
        prose.append(' '.join(parts))
    return prose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='./data/candidates.jsonl')
    parser.add_argument('--artifacts', default='./artifacts')
    parser.add_argument('--skip-embed', action='store_true')
    args = parser.parse_args()

    artifacts = Path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Load candidates                                                  #
    # ------------------------------------------------------------------ #
    print(f"Loading candidates from {args.candidates}...")
    candidates = load_candidates(args.candidates)
    n = len(candidates)
    print(f"Loaded {n:,} candidates")

    # ------------------------------------------------------------------ #
    # 2. Extract features, scores, and honeypot flags                     #
    # ------------------------------------------------------------------ #
    print("Extracting features...")
    candidate_ids = []
    all_features = []
    evidence_scores = np.zeros(n, dtype=np.float32)
    behavioral_mults = np.zeros(n, dtype=np.float32)
    honeypot_flags = np.zeros(n, dtype=bool)
    company_scores = np.zeros(n, dtype=np.float32)
    trajectory_scores = np.zeros(n, dtype=np.float32)
    career_prose_list = []
    full_prose_list = []   # for BM25 — full career prose

    for i, cand in enumerate(tqdm(candidates, desc='Features')):
        feats = extract_features(cand)
        hp = detect_honeypot(cand)
        beh = compute_behavioral_multiplier(cand.get('redrob_signals', {}))
        ev = compute_evidence_score(feats)
        cq = score_career_company_quality(cand.get('career_history', []))
        tr = compute_trajectory_score(cand.get('career_history', []))

        slim_feats = {k: v for k, v in feats.items() if k != 'career_prose'}

        candidate_ids.append(cand['candidate_id'])
        all_features.append(slim_feats)
        evidence_scores[i] = ev
        behavioral_mults[i] = beh
        honeypot_flags[i] = hp
        company_scores[i] = cq
        trajectory_scores[i] = tr
        career_prose_list.append(feats['career_prose'])
        full_prose_list.append(feats['career_prose'])

    print(f"Evidence scores: min={evidence_scores.min():.4f}  "
          f"max={evidence_scores.max():.4f}  "
          f"mean={evidence_scores.mean():.4f}")
    print(f"Honeypots detected: {honeypot_flags.sum()} ({100*honeypot_flags.mean():.1f}%)")
    print(f"Candidates with evidence_score > 0.30: {(evidence_scores > 0.30).sum():,}")

    # ------------------------------------------------------------------ #
    # 3. Build LTR feature matrix                                         #
    # ------------------------------------------------------------------ #
    print("Building LTR feature matrix...")
    X = build_feature_matrix(
        all_features, behavioral_mults, company_scores, trajectory_scores
    )

    # ------------------------------------------------------------------ #
    # 4. Save all structured data                                         #
    # ------------------------------------------------------------------ #
    print("Saving structured artifacts...")
    with open(artifacts / 'candidate_ids.pkl', 'wb') as f:
        pickle.dump(candidate_ids, f, protocol=4)
    with open(artifacts / 'features.pkl', 'wb') as f:
        pickle.dump(all_features, f, protocol=4)

    np.save(artifacts / 'evidence_scores.npy', evidence_scores)
    np.save(artifacts / 'behavioral_mults.npy', behavioral_mults)
    np.save(artifacts / 'honeypot_flags.npy', honeypot_flags)
    np.save(artifacts / 'company_scores.npy', company_scores)
    np.save(artifacts / 'trajectory_scores.npy', trajectory_scores)
    np.save(artifacts / 'feature_matrix.npy', X)

    print("Saved: candidate_ids, features, evidence_scores, behavioral_mults, "
          "honeypot_flags, company_scores, trajectory_scores, feature_matrix")

    # ------------------------------------------------------------------ #
    # 5. Build BM25 index (fast — ~30 seconds)                            #
    # ------------------------------------------------------------------ #
    print("Building BM25 index...")
    from src.bm25_recall import build_bm25_index
    build_bm25_index(full_prose_list, str(artifacts / 'bm25_index.pkl'))

    if args.skip_embed:
        print("Skipping embedding step (--skip-embed).")
        _print_summary(artifacts)
        return

    # ------------------------------------------------------------------ #
    # 6. Download and save embedding model locally                        #
    # ------------------------------------------------------------------ #
    model_dir = str(artifacts / 'bge-small')
    if not Path(model_dir).exists():
        print(f"Downloading {MODEL_NAME} -> {model_dir} ...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
        model.save(model_dir)
        print("Model saved locally.")
    else:
        print(f"Loading model from {model_dir}...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_dir)

    model.max_seq_length = MAX_SEQ_LEN

    # ------------------------------------------------------------------ #
    # 7. Embed truncated career prose                                      #
    # ------------------------------------------------------------------ #
    emb_path = artifacts / 'embeddings.npy'
    if emb_path.exists():
        print(f"{emb_path} exists — skipping re-embedding.")
    else:
        truncated_prose = build_truncated_prose(candidates)
        avg_len = sum(len(p) for p in truncated_prose) // n
        print(f"Embedding {n:,} candidates (avg {avg_len} chars, "
              f"max_seq={MAX_SEQ_LEN} tokens, batch={BATCH_SIZE})...")
        embeddings = model.encode(
            truncated_prose,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embeddings = embeddings.astype(np.float32)
        np.save(emb_path, embeddings)
        print(f"Saved embeddings: shape={embeddings.shape}, "
              f"size={embeddings.nbytes/1e6:.1f} MB")

    _print_summary(artifacts)


def _print_summary(artifacts):
    print("\nArtifacts:")
    total_mb = 0
    for f in sorted(Path(artifacts).iterdir()):
        if f.is_file():
            mb = f.stat().st_size / 1e6
            total_mb += mb
            print(f"  {f.name:<35} {mb:6.1f} MB")
        else:
            print(f"  {f.name}/")
    print(f"  Total: {total_mb:.1f} MB")


if __name__ == '__main__':
    main()
