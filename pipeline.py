"""
pipeline.py — full reproduction pipeline (from the released candidates.jsonl).

This regenerates EVERY artifact the ranking step needs, then produces the
submission CSV. It is the exact chain that builds our shipped result and is
documented in the README as the Stage-3 reproduction command.

Important: the pipeline is feature-only — it needs NO embeddings, BM25, or
cross-encoder (those were validated to hurt on the honest gold set and are not
used at rank time). So reproduction is fast (~15-25 min total, CPU-only) and
needs no model downloads.

Chain:
  1. recompute_features.py      -> candidate_ids.pkl, features.pkl, feature_matrix.npy,
                                   evidence/behavioral/honeypot/company/trajectory arrays
  2. weak_supervision.py        -> eval/labels_consensus*.json  (Snorkel-style consensus;
                                   semantic/lexical LFs degrade gracefully w/o embeddings)
  3. precompute_authenticity.py -> authenticity_mult/score.npy, authenticity_flags.pkl
  4. train_ltr.py               -> ltr_model.json + lgb_model.txt (XGB+LGB LambdaMART)
  5. rank.py                    -> submission CSV (pure LTR x behavioral x location x authenticity)
  6. validate_submission.py     -> format check

Usage:
    python pipeline.py                       # full rebuild from candidates.jsonl
    python pipeline.py --skip-features       # reuse existing features.pkl (faster)
    python pipeline.py --output team_xxx.csv
"""

import argparse
import subprocess
import sys
import time


def run(cmd, desc, allow_fail=False):
    print(f"\n{'='*64}\n>>> {desc}\n    $ python {cmd}\n{'='*64}")
    t0 = time.time()
    rc = subprocess.run([sys.executable] + cmd.split()).returncode
    dt = time.time() - t0
    if rc != 0:
        print(f"FAILED (exit {rc}) after {dt:.0f}s")
        return allow_fail
    print(f"OK in {dt:.0f}s")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-features', action='store_true',
                    help='reuse existing artifacts/features.pkl (skip ~10-min recompute)')
    ap.add_argument('--candidates', default='./data/candidates.jsonl')
    ap.add_argument('--output', default='./submission.csv')
    args = ap.parse_args()

    LABELS = './eval/labels_consensus_balanced.json'
    steps = []
    if not args.skip_features:
        steps.append(("recompute_features.py", "1/6 Extract features + base scores (parallel)"))
    steps += [
        ("weak_supervision.py", "2/6 Snorkel-style consensus labels"),
        ("precompute_authenticity.py", "3/6 Claim-vs-evidence authenticity penalties"),
        (f"train_ltr.py --labels {LABELS}", "4/6 Train XGBoost + LightGBM LambdaMART"),
        (f"rank.py --candidates {args.candidates} --out {args.output}", "5/6 Rank -> submission CSV"),
        (f"validate_submission.py {args.output}", "6/6 Validate submission format"),
    ]

    for cmd, desc in steps:
        if not run(cmd, desc, allow_fail=cmd.startswith('validate')):
            print(f"\nPipeline FAILED at: {desc}\nFix the error above and re-run.")
            sys.exit(1)

    print(f"\n{'='*64}\nPipeline complete -> {args.output}\n"
          f"Honest quality check: python eval/gold_eval.py  (expect composite ~0.907)\n"
          f"Eyeball the picks:     python eval/output_review.py\n{'='*64}")


if __name__ == '__main__':
    main()
