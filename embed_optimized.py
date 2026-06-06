"""
embed_optimized.py — Optimized embedding generation with smaller batches.

Uses batch_size=32 and max_seq_length=96 for better CPU performance.
Run this overnight. Expected time: ~3-4 hours on CPU.

Usage:
    python embed_optimized.py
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
BATCH_SIZE = 32     # Smaller batches = less padding overhead
MAX_SEQ_LEN = 96    # 96 tokens ≈ 400 chars (headline + summary start)
CHECKPOINT_EVERY = 50  # Save checkpoint every N batches


def main():
    final_path = ARTIFACTS / 'embeddings.npy'
    checkpoint_path = ARTIFACTS / 'embeddings_checkpoint.npy'
    checkpoint_idx_path = ARTIFACTS / 'embeddings_checkpoint_idx.txt'

    if final_path.exists():
        print(f"{final_path} already exists. Delete to regenerate.")
        return

    # Load candidate ordering
    with open(ARTIFACTS / 'candidate_ids.pkl', 'rb') as f:
        candidate_ids = pickle.load(f)
    n = len(candidate_ids)
    print(f"  {n:,} candidates")

    # Build candidate prose (headline + summary + first role desc)
    print("Building prose...")
    with open(ARTIFACTS / 'features.pkl', 'rb') as f:
        all_features = pickle.load(f)

    # Use truncated career prose for each candidate
    prose_list = []
    for feats in all_features:
        prose = feats.get('career_prose', '')
        # Truncate to ~400 chars (96 tokens max)
        prose_list.append(prose[:400])

    avg_len = sum(len(p) for p in prose_list) // n
    print(f"  Avg length: {avg_len} chars")

    # Load model
    model_dir = str(ARTIFACTS / 'bge-small')
    print(f"Loading model from {model_dir}...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_dir, local_files_only=True)
    model.max_seq_length = MAX_SEQ_LEN
    print(f"  max_seq_length: {MAX_SEQ_LEN} tokens")

    # Check for checkpoint
    start_idx = 0
    embeddings = None
    if checkpoint_path.exists() and checkpoint_idx_path.exists():
        start_idx = int(checkpoint_idx_path.read_text().strip())
        if start_idx < n:
            print(f"Resuming from checkpoint at index {start_idx:,}")
            embeddings = np.load(checkpoint_path)

    if embeddings is None:
        # Infer embedding dimension
        test_emb = model.encode(['test'], normalize_embeddings=True, convert_to_numpy=True)
        dim = test_emb.shape[1]
        embeddings = np.zeros((n, dim), dtype=np.float32)
        print(f"  Embedding dim: {dim}")

    # Generate in batches with checkpointing
    print(f"\nGenerating embeddings (batch={BATCH_SIZE}, seq={MAX_SEQ_LEN})...")
    print("Ctrl+C to stop (progress is saved every 50 batches)")

    from tqdm import tqdm
    try:
        batches = range(start_idx, n, BATCH_SIZE)
        for i, batch_start in enumerate(tqdm(batches, desc='Batches')):
            batch_end = min(batch_start + BATCH_SIZE, n)
            batch = prose_list[batch_start:batch_end]
            batch_emb = model.encode(
                batch, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False
            )
            embeddings[batch_start:batch_end] = batch_emb

            # Checkpoint
            if (i + 1) % CHECKPOINT_EVERY == 0:
                np.save(checkpoint_path, embeddings)
                checkpoint_idx_path.write_text(str(batch_end))
    except KeyboardInterrupt:
        print("\nInterrupted! Saving checkpoint...")
        np.save(checkpoint_path, embeddings)
        checkpoint_idx_path.write_text(str(batch_start))
        print(f"Checkpoint saved at index {batch_start:,}")
        return

    # Save final
    np.save(final_path, embeddings)
    print(f"\nSaved embeddings.npy: shape={embeddings.shape}")
    print(f"Verified OK: {np.linalg.norm(embeddings[0]):.4f} (should be ~1.0)")

    # Cleanup checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    if checkpoint_idx_path.exists():
        checkpoint_idx_path.unlink()


if __name__ == '__main__':
    main()
