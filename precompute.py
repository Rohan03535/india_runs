"""
Precompute script — run this ONCE (unlimited time, any machine).

Produces artifacts/ that the ranking step loads in <5 minutes:
  - candidate_ids.pkl      list[str] of 100K candidate IDs (index order)
  - evidence_scores.npy    float32 array (100K,)
  - behavioral_mults.npy   float32 array (100K,)
  - honeypot_flags.npy     bool array (100K,)
  - features.pkl           list[dict] of extracted features (for reasoning)
  - embeddings.npy         float32 array (100K, 384) — normalized
  - bge-small/             local copy of the embedding model weights

Usage:
    python precompute.py --candidates ./data/candidates.jsonl

The model is downloaded from HuggingFace on first run and cached locally.
Subsequent runs (and the ranking step) use the local cache only.
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.features import extract_features
from src.honeypot import detect_honeypot
from src.behavioral import compute_behavioral_multiplier
from src.scorer import compute_evidence_score


BATCH_SIZE = 512
MODEL_NAME = 'BAAI/bge-small-en-v1.5'


def load_candidates(path):
    candidates = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', default='./data/candidates.jsonl',
                        help='Path to candidates.jsonl')
    parser.add_argument('--artifacts', default='./artifacts',
                        help='Output directory for artifacts')
    parser.add_argument('--skip-embed', action='store_true',
                        help='Skip embedding step (features only)')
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
    print("Extracting features, evidence scores, behavioral multipliers...")
    candidate_ids = []
    all_features = []
    evidence_scores = np.zeros(n, dtype=np.float32)
    behavioral_mults = np.zeros(n, dtype=np.float32)
    honeypot_flags = np.zeros(n, dtype=bool)
    career_prose_list = []

    for i, cand in enumerate(tqdm(candidates, desc='Features')):
        feats = extract_features(cand)
        hp = detect_honeypot(cand)
        beh = compute_behavioral_multiplier(cand.get('redrob_signals', {}))
        ev = compute_evidence_score(feats)

        candidate_ids.append(cand['candidate_id'])
        # Store only reasoning-relevant fields (drop career_prose to save ~300MB)
        slim_feats = {k: v for k, v in feats.items() if k != 'career_prose'}
        all_features.append(slim_feats)
        evidence_scores[i] = ev
        behavioral_mults[i] = beh
        honeypot_flags[i] = hp
        career_prose_list.append(feats['career_prose'])

    print(f"Evidence scores: min={evidence_scores.min():.4f}  "
          f"max={evidence_scores.max():.4f}  "
          f"mean={evidence_scores.mean():.4f}")
    print(f"Honeypots detected: {honeypot_flags.sum()} ({100*honeypot_flags.mean():.1f}%)")
    n_high = (evidence_scores > 0.3).sum()
    print(f"Candidates with evidence_score > 0.30: {n_high:,}")

    # Save structured data
    print("Saving candidate IDs and scores...")
    with open(artifacts / 'candidate_ids.pkl', 'wb') as f:
        pickle.dump(candidate_ids, f, protocol=4)
    with open(artifacts / 'features.pkl', 'wb') as f:
        pickle.dump(all_features, f, protocol=4)
    np.save(artifacts / 'evidence_scores.npy', evidence_scores)
    np.save(artifacts / 'behavioral_mults.npy', behavioral_mults)
    np.save(artifacts / 'honeypot_flags.npy', honeypot_flags)
    print("Saved: candidate_ids.pkl, features.pkl, evidence_scores.npy, "
          "behavioral_mults.npy, honeypot_flags.npy")

    if args.skip_embed:
        print("Skipping embedding step (--skip-embed).")
        return

    # ------------------------------------------------------------------ #
    # 3. Download and save embedding model locally                        #
    # ------------------------------------------------------------------ #
    model_dir = str(artifacts / 'bge-small')
    if not Path(model_dir).exists():
        print(f"Downloading {MODEL_NAME} -> {model_dir} ...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(MODEL_NAME)
        model.save(model_dir)
        print("Model saved locally.")
    else:
        print(f"Model already at {model_dir}, loading...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_dir)

    # ------------------------------------------------------------------ #
    # 4. Embed career prose for all candidates                            #
    # ------------------------------------------------------------------ #
    emb_path = artifacts / 'embeddings.npy'
    if emb_path.exists():
        print(f"{emb_path} already exists — delete it to re-embed.")
    else:
        print(f"Embedding {n:,} candidate profiles (batch_size={BATCH_SIZE})...")
        print("This may take 20-40 minutes on CPU. On GPU it's ~2 minutes.")
        embeddings = model.encode(
            career_prose_list,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embeddings = embeddings.astype(np.float32)
        np.save(emb_path, embeddings)
        print(f"Embeddings saved: shape={embeddings.shape}, "
              f"size={embeddings.nbytes / 1e6:.1f} MB")

    print("\nPrecompute complete. Artifacts directory:")
    for f in sorted(artifacts.iterdir()):
        size_mb = f.stat().st_size / 1e6 if f.is_file() else 0
        print(f"  {f.name:<30} {size_mb:.1f} MB" if f.is_file() else f"  {f.name}/")


if __name__ == '__main__':
    main()
