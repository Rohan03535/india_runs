"""
embed_only.py — Embedding step only.

Run this after precompute.py --skip-embed has succeeded.
Generates embeddings.npy for all 100K candidates.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ARTIFACTS = Path('./artifacts')
DATA_FILE = './data/candidates.jsonl'
MODEL_NAME = 'BAAI/bge-small-en-v1.5'
BATCH_SIZE = 512


def main():
    emb_path = ARTIFACTS / 'embeddings.npy'
    if emb_path.exists():
        print(f"{emb_path} already exists. Delete it to re-embed.")
        return

    # Load candidate IDs to get order
    print("Loading candidate IDs...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    n = len(candidate_ids)
    print(f"  {n:,} candidates")

    # Build career prose for each candidate in order
    print("Building career prose from candidates.jsonl...")
    career_prose_map = {}
    with open(DATA_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cand = json.loads(line)
            profile = cand['profile']
            parts = []
            if profile.get('headline'):
                parts.append(profile['headline'])
            if profile.get('summary'):
                parts.append(profile['summary'])
            for role in cand.get('career_history', []):
                desc = role.get('description', '')
                if desc:
                    parts.append(desc)
            career_prose_map[cand['candidate_id']] = ' '.join(parts)

    # Ordered list
    prose_list = [career_prose_map[cid] for cid in candidate_ids]
    print(f"  Career prose built for {len(prose_list):,} candidates")
    print(f"  Avg length: {sum(len(p) for p in prose_list) // len(prose_list)} chars")

    # Download/load model
    model_dir = str(ARTIFACTS / 'bge-small')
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

    # Generate embeddings
    print(f"Generating embeddings (batch_size={BATCH_SIZE})...")
    print("Estimated time: 20-40 minutes on CPU.")
    embeddings = model.encode(
        prose_list,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = embeddings.astype(np.float32)

    np.save(emb_path, embeddings)
    print(f"\nSaved embeddings: shape={embeddings.shape}, size={embeddings.nbytes/1e6:.1f} MB")
    print(f"Path: {emb_path}")

    # Verify
    check = np.load(emb_path)
    assert check.shape == (n, embeddings.shape[1]), "Verification failed"
    print(f"Verification OK: {check.shape}")


if __name__ == '__main__':
    main()
