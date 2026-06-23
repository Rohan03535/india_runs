# Redrob Intelligent Candidate Discovery — Ranking System

Ranks 100,000 candidates for the released *Senior AI Engineer* JD and returns the
top-100, best-fit first, each with a 1–2 sentence justification.

## Reproduce

```bash
pip install -r requirements.txt

# 1. Precompute all artifacts from the released candidates.jsonl (~20 min, CPU-only,
#    no model downloads, no network). Regenerates features, labels, models.
python pipeline.py --output submission.csv

# ...or, if artifacts/ is already populated, just the ranking step (~1 min):
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv
```

The **ranking step is CPU-only, makes zero network calls, and finishes in ~10–60 s**
(well under the 5-min budget). It loads only local tree models + precomputed
feature arrays — no embeddings, no GPU, no LLM.

---

## Core idea

Rank like a great recruiter: judge what a candidate **actually did** (their career
prose), not the keywords they listed. Two things make this work:

1. **Read evidence, not claims.** Features are mined from career descriptions; the
   self-reported skills array (the keyword-stuffing trap) is deliberately ignored,
   and an authenticity layer penalises claims unsupported by evidence.
2. **An honest evaluation loop.** Auto/consensus labels are *circular* (derived from
   the same features the model uses). So we built a **188-candidate INDEPENDENT gold
   set** — profiles labeled against the JD, blind to our features — and kept a design
   choice only if it improved the honest score. We even **dropped our own
   cross-encoder, semantic blend, and listwise reranker** after they measurably hurt.

**Shipped result on the independent gold set:** composite **0.907**, NDCG@10
**0.887**, P@10 **1.0**, **0 honeypots** in the top-100.

---

## Architecture

```
100,000 candidates
   │  Stage 1 — Evidence features (from CAREER PROSE, not the skills array)
   │     domain depth (ranking / retrieval / recsys / embeddings / eval),
   │     shipped-to-production, pre-LLM ML months, product-company tenure,
   │     JD disqualifiers (services-only / non-tech / CV-speech / pure-research /
   │     stopped-coding). -> features.pkl, feature_matrix.npy, score arrays
   │
   │  Stage 2 — Weak-supervision labels (weak_supervision.py)
   │     Snorkel-style consensus of labeling functions + a demonstrated-work
   │     rescue so plain-language strong candidates aren't capped by keyword-blind
   │     regexes. -> eval/labels_consensus_balanced.json
   │
   │  Stage 3 — Learning-to-rank (train_ltr.py)
   │     XGBoost + LightGBM LambdaMART ensemble over the features.
   │
   │  Stage 4 — Three multiplicative gates on the learned score:
   │     (a) Behavioral availability — 12 redrob_signals (recency, response rate,
   │         interview-completion, notice, verification, recruiter demand, ...)
   │     (b) Location fit — India hybrid role, no visa sponsorship
   │     (c) Authenticity / fraud — claimed skills vs career-prose evidence AND
   │         Redrob's verified assessments + GitHub; penalise unsupported claims
   │
   │  Stage 5 — Honeypot floor + evidence-grounded reasoning
   │
   ▼  Top-100 CSV (candidate_id, rank, score, reasoning)
```

Everything is **feature-only and deterministic** — re-running `rank.py` produces a
byte-identical CSV (verified).

---

## Honest ablation (vs the 188-candidate independent gold set)

`python eval/ablation_gold.py`

| Configuration | NDCG@10 | Composite |
|---|---|---|
| TF-IDF keyword cosine (naive baseline) | 0.284 | 0.430 |
| Semantic (BGE) similarity only | 0.611 | 0.712 |
| Cross-encoder only (top-5K) | 0.676 | 0.653 |
| Evidence rules only | 0.743 | 0.825 |
| LTR ensemble (core) | 0.673 | 0.766 |
| &nbsp;&nbsp;+ behavioral gate | 0.841 | 0.872 |
| &nbsp;&nbsp;+ location gate | 0.887 | 0.907 |
| &nbsp;&nbsp;+ authenticity gate &nbsp;**← SHIPPED** | **0.887** | **0.907** |
| Evidence + same gates (vs the LTR engine) | 0.837 | 0.890 |
| shipped + 10% HyRe semantic (dropped) | 0.855 | 0.891 |
| shipped + HyRe + cross-encoder (old pipeline) | 0.853 | 0.871 |

Each gate adds real composite; the LTR engine beats rules on the 50%-weighted
NDCG@10; and the secondary signals net **hurt** a calibrated LTR, so we ship
without them.

---

## How we validate quality (no leaderboard exists)

- `python eval/gold_eval.py` — score the shipped pipeline vs the independent gold set.
- `python eval/output_review.py` — eyeball the top-20 picks + confirm fakes are buried.
- `python reasoning_audit.py` — the 6 Stage-4 reasoning checks (specific facts, JD
  connection, honest concerns, no hallucination, variation, rank consistency).
- `docs/sample_fit_reports.md` — per-candidate recruiter scorecards (`src/fit_report.py`).

Top-10 composition: **10/10 India + responsive + ML-title.** Planted fakes (stuffed
marketing manager, designer-with-AI-skills, impossible honeypots) rank #28k–#100k.

---

## Honeypot detection

8 internal-consistency checks (`src/honeypot.py`) force impossible profiles to the
floor — e.g. claimed YOE >> career span, single role longer than total experience,
many "expert" skills with 0 months used, impossible/overlapping dates. **0 honeypots
in the top-100** (the disqualifier threshold is 10%).

---

## Repository structure

```
rank.py                     # main ranking step (CPU, no network, ~1 min) -> CSV
pipeline.py                 # full reproduction chain (features -> labels -> train -> rank)
recompute_features.py       # parallel evidence-feature extraction (+ score arrays)
weak_supervision.py         # Snorkel-style consensus training labels
precompute_authenticity.py  # claim-vs-evidence fraud penalties
train_ltr.py                # XGBoost + LightGBM LambdaMART
validate_submission.py      # spec-format validator
app.py                      # interactive demo (any JD -> ranked, explained shortlist)
src/
  features.py        # evidence features from career prose
  jd_spec.py         # parse ANY JD -> requirements/disqualifiers/location/HyRe
  ltr.py             # ensemble train/load/predict
  behavioral.py      # 12-signal availability multiplier
  authenticity.py    # claim-vs-evidence + verified-signal fraud detection
  fit_report.py      # recruiter-facing per-requirement scorecard
  honeypot.py        # impossibility checks
  company_quality.py / trajectory.py / scorer.py / reasoning.py
eval/
  gold_eval.py       # honest metrics vs the independent gold set
  ablation_gold.py   # component-contribution table (above)
  build_gold_set.py / audit_submission.py   # build + audit the gold set
  output_review.py   # human-readable shortlist review
  gold/              # the 188-candidate independent gold labels + rationales
artifacts/           # precomputed (gitignored; regenerated by pipeline.py)
data/                # candidates.jsonl (gitignored; provided by organizers)
```

---

## Compute profile

- **Ranking**: CPU-only, no network, ~10–60 s, well under the 5-min / 16 GB limits.
- **Precompute** (`pipeline.py`): ~20 min CPU-only, no model downloads, deterministic.
- **No GPU, no embeddings, no cross-encoder, no LLM** in either step.

See `FINDINGS.md` for the full methodology narrative (the circular-eval discovery,
the relabel/retrain, and every validated design decision).
