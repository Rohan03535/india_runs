"""
embed_fast.py — Fast embedding variant using truncated text.

The full career prose averages 1757 chars / ~350 tokens, causing
each batch to take ~108 seconds on CPU (O(n²) attention).

This script uses max_seq_length=128 which caps at ~512 chars per
candidate, targeting the most discriminative text (headline + summary
start). Expected time: ~15 sec/batch × 196 batches = ~50 minutes.

The quality tradeoff: headline + summary captures domain (ML/NLP/
search/ranking) well even without full description text. The evidence
scorer already reads full descriptions; embedding is for recall only.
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
BATCH_SIZE = 256   # Smaller batch for stability
MAX_SEQ_LEN = 128  # Cap tokens — dramatically speeds up O(n²) attention


def main():
    # Save to temp path to avoid conflicting with any running slow embedder
    out_path = ARTIFACTS / 'embeddings_fast.npy'
    final_path = ARTIFACTS / 'embeddings.npy'
    if final_path.exists():
        print(f"{final_path} already exists. Nothing to do.")
        return
    if out_path.exists():
        print(f"Resuming: {out_path} exists, renaming to {final_path}")
        import shutil
        shutil.move(str(out_path), str(final_path))
        return

    # Load candidate IDs for ordering
    print("Loading candidate IDs...")
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    n = len(candidate_ids)
    print(f"  {n:,} candidates")

    # Build TRUNCATED career prose (headline + summary only)
    # This is the key speedup: 1757 → ~400 chars avg = 80 tokens avg
    print("Building truncated career prose...")
    prose_map = {}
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
                # First 400 chars of summary = first 2-3 sentences
                parts.append(profile['summary'][:400])
            # First career description only (most recent, most relevant)
            history = cand.get('career_history', [])
            if history:
                desc = history[0].get('description', '')
                if desc:
                    parts.append(desc[:300])
            prose_map[cand['candidate_id']] = ' '.join(parts)

    prose_list = [prose_map[cid] for cid in candidate_ids]
    avg_len = sum(len(p) for p in prose_list) // n
    print(f"  Avg length: {avg_len} chars (was 1757 in full-prose mode)")

    # Load model
    model_dir = str(ARTIFACTS / 'bge-small')
    print(f"Loading model from {model_dir}...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_dir, local_files_only=True)
    model.max_seq_length = MAX_SEQ_LEN
    print(f"  max_seq_length set to {MAX_SEQ_LEN} tokens")

    # Generate embeddings
    print(f"\nGenerating embeddings (batch_size={BATCH_SIZE}, max_seq={MAX_SEQ_LEN})...")
    print("Estimated time: 30-60 minutes on CPU.")
    embeddings = model.encode(
        prose_list,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = embeddings.astype(np.float32)

    np.save(out_path, embeddings)
    print(f"\nSaved temp: shape={embeddings.shape}, {embeddings.nbytes/1e6:.1f} MB")

    # Rename to final path (only if final doesn't exist yet)
    if not final_path.exists():
        import shutil
        shutil.move(str(out_path), str(final_path))
        print(f"Renamed to {final_path}")
    else:
        print(f"Final path {final_path} already exists — keeping temp file")

    check = np.load(final_path if final_path.exists() else out_path)
    assert check.shape[0] == n
    print(f"Verified OK: shape={check.shape}")


if __name__ == '__main__':
    main()
