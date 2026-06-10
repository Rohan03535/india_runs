"""
precompute_authenticity.py — score claim-vs-evidence authenticity for all 100K.

Writes:
  artifacts/authenticity_mult.npy   — soft penalty multiplier per candidate [0.35,1.0]
  artifacts/authenticity_score.npy  — raw authenticity score [0,1]
  artifacts/authenticity_flags.pkl  — list of human-readable flag-lists (for reasoning)

All offline / CPU. Run once after features.pkl exists.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from src.authenticity import compute_authenticity

ARTS = Path('./artifacts')


def main():
    ids = pickle.load(open(ARTS / 'candidate_ids.pkl', 'rb'))
    feats = pickle.load(open(ARTS / 'features.pkl', 'rb'))
    idx = {c: i for i, c in enumerate(ids)}
    n = len(ids)

    mult = np.ones(n, dtype=np.float32)
    score = np.ones(n, dtype=np.float32)
    flags = [[] for _ in range(n)]

    n_flagged = 0
    for line in tqdm(open('data/candidates.jsonl', encoding='utf-8'), total=n, desc='authenticity'):
        line = line.strip()
        if not line:
            continue
        c = json.loads(line)
        cid = c['candidate_id']
        if cid not in idx:
            continue
        i = idx[cid]
        a = compute_authenticity(c, feats[i])
        mult[i] = a['authenticity_penalty']
        score[i] = a['authenticity_score']
        flags[i] = a['flags']
        if a['flags']:
            n_flagged += 1

    np.save(ARTS / 'authenticity_mult.npy', mult)
    np.save(ARTS / 'authenticity_score.npy', score)
    with open(ARTS / 'authenticity_flags.pkl', 'wb') as f:
        pickle.dump(flags, f)

    print(f"\nFlagged {n_flagged:,} / {n:,} candidates with >=1 authenticity concern")
    print(f"Penalty distribution: <0.5: {(mult<0.5).sum():,}  "
          f"0.5-0.8: {((mult>=0.5)&(mult<0.8)).sum():,}  >=0.8: {(mult>=0.8).sum():,}")
    print("Saved authenticity_mult.npy, authenticity_score.npy, authenticity_flags.pkl")


if __name__ == '__main__':
    main()
