"""
pipeline.py — Full pipeline orchestrator v2.

Run order for a full build from scratch:
  1. recompute_features.py   (~20 min) — extract v2 features for 100K candidates
  2. auto_label.py           (~2 min)  — depth-aware tier labels
  3. train_ltr.py            (~1 min)  — XGBoost + LightGBM ensemble
  4. rank.py                 (~15 sec) — generate submission
  5. validate_submission.py           — check format

Optional (improves quality, can be run in background):
  A. embed_fast.py           (~45 min) — BGE-small semantic embeddings
  B. precompute_cross_encoder.py (~30 min) — cross-encoder for top 10K

Usage:
    python pipeline.py                          # full rebuild
    python pipeline.py --skip-features         # skip feature recompute
    python pipeline.py --skip-label            # skip auto-label (keep existing)
    python pipeline.py --output myteam.csv
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def run(cmd, desc="", allow_fail=False):
    print(f"\n{'='*60}")
    print(f">>> {desc or cmd}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable] + cmd.split(),
        capture_output=False,
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"FAILED (exit {result.returncode}) in {elapsed:.1f}s")
        if not allow_fail:
            return False
    else:
        print(f"Done in {elapsed:.1f}s")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-features', action='store_true',
                        help='Skip feature recompute (use existing features.pkl)')
    parser.add_argument('--skip-label', action='store_true',
                        help='Skip auto-label (use existing labels_balanced.json)')
    parser.add_argument('--output', default='./submission.csv')
    parser.add_argument('--labels', default='./eval/labels_balanced.json')
    args = parser.parse_args()

    steps = []

    # 1. Feature recompute (v2 schema with depth features)
    if not args.skip_features:
        steps.append(("recompute_features.py", "Re-extract features (v2: depth/edu/research signals)", False))
    else:
        print("Skipping feature recompute (--skip-features)")

    # 2. Auto-label
    if not args.skip_label:
        steps.append(("auto_label.py", "Auto-label with depth-aware tier assignment", False))

    # 3. Train LTR ensemble
    steps.append((f"train_ltr.py --labels {args.labels}",
                   "Train XGBoost + LightGBM LambdaMART ensemble", False))

    # 4. Rank
    steps.append((f"rank.py --candidates ./data/candidates.jsonl --out {args.output}",
                   "Generate ranked submission (LTR+CE+BM25+semantic)", False))

    # 5. Validate
    steps.append((f"validate_submission.py {args.output}",
                   "Validate submission format", True))

    for cmd, desc, allow_fail in steps:
        ok = run(cmd, desc, allow_fail)
        if not ok and not allow_fail:
            print(f"\nPipeline FAILED at: {desc}")
            print("Fix the error above and re-run.")
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"Pipeline complete! Output: {args.output}")
    print(f"\nNext steps:")
    print(f"  Ablation:      python eval/ablation.py --labels ./eval/labels_auto.json")
    print(f"  Cross-encoder: python precompute_cross_encoder.py  (improves top-K)")
    print(f"  Embeddings:    python embed_fast.py                 (if not done)")
    print(f"  Re-rank:       python rank.py --candidates ./data/candidates.jsonl --out {args.output}")


if __name__ == '__main__':
    main()
