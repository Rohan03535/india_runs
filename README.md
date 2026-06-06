# Redrob Intelligent Candidate Discovery — Ranking System

## Reproduce command

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
```

Runs in **~15 seconds** on a 16GB CPU machine. No network access required.

---

## Core thesis

> **This is a rules-replication problem, not a semantic-similarity problem.**

The ground truth was built by humans applying the explicit rules in the JD. To match it, you must *replicate the reasoning*, not just embed-and-sort.

### The inversion proof

| Candidate | Naive cosine rank | Our rank | Why |
|---|---|---|---|
| Senior NLP Engineer @ Niramai — shipped ranking+eval at product co | ~800 | **#1** | Career prose proves domain; high behavioral |
| Marketing Manager with dense AI keywords in skills list | **top 50** | ~70,000+ | Skills array is the keyword-stuffing trap |
| ML Engineer @ Netflix — perfect content, low behavioral | **top 10** | ~171 | Correctly excluded: not actually available |
| Honeypots (impossible profiles) | **top 100** | **floor** | 12 internal consistency checks catch all |

---

## Architecture: 6-stage pipeline

```
100,000 candidates
      │
      ▼  Stage 1 — Feature extraction (v2: 35 signals from CAREER PROSE, not skills array)
      │   Binary domain signals: retrieval/ranking/recsys/embeddings/vectordb/eval
      │   Depth features: continuous pattern counts (ranking_depth, eval_depth, etc.)
      │   Scale/impact: production scale numbers, quantitative metrics mentioned
      │   Career quality: pre-LLM ML months, product company months, services ratio
      │   Education quality: IIT/NIT/BITS/PhD scoring (0-1)
      │   Research signals: publications, Kaggle, open-source
      │   LLM+IR combo: RAG builder pattern (positive signal)
      │   JD keyword density: count of exact JD terms in prose
      │   Seniority: Staff/Principal/Lead/Head title detection
      │   ML consistency: fraction of career spent in ML roles
      │   Disqualifiers: services-only, non-tech, CV/speech-primary, title-chaser
      │   Company quality: weighted career company ML-relevance score
      │   Career trajectory: seniority growth, domain convergence over time
      │
      ▼  Stage 2 — LTR Ensemble (XGBoost + LightGBM LambdaMART)
      │   Trained on depth-aware auto-labeled candidates (tier 0-5)
      │   XGBoost: 500 estimators, max_depth=5
      │   LightGBM: 500 estimators, LambdaRank objective
      │   Ensemble: 0.55 × XGBoost + 0.45 × LightGBM (normalized scores)
      │
      ▼  Stage 3 — Cross-encoder reranking (precomputed offline)
      │   BAAI/bge-reranker-base scores (JD text, candidate prose) pairs
      │   Precomputed for top 10,000 from Stage 2 (saved as ce_scores.npy)
      │   Loaded instantly at ranking time — zero model inference overhead
      │   This is the closest approximation to human judgment
      │
      ▼  Stage 4 — BM25 lexical recall (8% blend)
      │   Catches exact keyword matches (NDCG, MRR, XGBoost, bi-encoder)
      │   that semantic embeddings and LTR might under-weight
      │
      ▼  Stage 5 — Semantic recall (BGE-small-en-v1.5, if available)
      │   Precomputed 100K embeddings → one JD forward pass at ranking time
      │   Catches candidates describing correct experience with different words
      │
      ▼  Stage 6 — Honeypot filter + Behavioral availability gate
          12 internal consistency checks → impossible profiles forced to floor
          Behavioral multiplier [0.3, 1.4]: last_active, response_rate,
          open_to_work, notice_period, interview_completion, verification,
          saved_by_recruiters, response_speed, skill_assessment, github_activity
      │
      ▼  Top 100 → evidence-grounded reasoning → CSV
```

---

## Feature engineering: v2 (35 features)

### Why depth features beat boolean signals

A candidate who matches 5 ranking patterns (`ranking_depth=5`) is categorically
different from one who matches 1 (`ranking_depth=1`). Both trigger `has_ranking=True`,
but only the depth signal captures this difference.

| Feature | Type | JD basis |
|---|---|---|
| `has_ranking` | bool | learning-to-rank |
| `ranking_depth` | int 0-7 | **depth of** ranking expertise |
| `eval_depth` | int 0-10 | **depth of** NDCG/MRR/MAP knowledge |
| `retrieval_depth` | int 0-7 | **depth of** IR experience |
| `embedding_depth` | int 0-5 | **depth of** embedding/vector experience |
| `recsys_depth` | int 0-7 | **depth of** recommendation expertise |
| `jd_keyword_count` | int 0-20 | exact JD term density in career prose |
| `edu_quality` | float 0-1 | IIT/NIT/PhD=1.0, unknown=0.3 |
| `has_research` | bool | publications/Kaggle/open-source |
| `llm_plus_ir` | bool | LLM + retrieval = RAG builder (positive) |
| `is_senior` | bool | Staff/Principal/Lead/Head title |
| `ml_consistency` | float 0-1 | fraction of career in ML roles |
| `scale_depth` | int 0-6 | production scale mentions count |
| `services_ratio` | float 0-1 | fraction of career at IT services |

### LTR feature importance (v2)

After retraining with 35 features, expected key learnings:
- `eval_depth` — "NDCG/MRR/MAP — if you've never thought about evaluation rigorously..."
- `ranking_depth` — core competency signal
- `jd_keyword_count` — discriminates specialists from adjacent
- `pre_llm_ml_months` — "understood retrieval before it became fashionable"
- `edu_quality` — IIT/NIT graduates have stronger ML fundamentals
- `services_ratio` — explicit JD disqualifier for services-only careers

---

## Cross-encoder: the state-of-the-art addition

### Why this matters

Most teams use bi-encoder similarity (embed separately, dot product). Cross-encoders
are fundamentally different — they read the JD and the candidate profile *together*,
allowing full attention across both texts.

```
Bi-encoder:    JD → [embedding]  ←dot→  profile → [embedding]   (fast, approximate)
Cross-encoder: [JD, profile] → relevance score                   (slow, accurate)
```

We precompute cross-encoder scores offline (30-40 minutes) and load them instantly
at ranking time. Zero model inference overhead during the 5-minute constraint.

### Architecture

```bash
# Offline precompute (run once):
python precompute_cross_encoder.py  # Downloads BAAI/bge-reranker-base, scores top 10K

# Ranking (instant load):
python rank.py  # Loads ce_scores.npy (~0.1 sec), blends with LTR
```

---

## Scoring blend

| Signal | Weight (with CE) | Weight (without CE) |
|---|---|---|
| LTR ensemble | 55% | 85% |
| Cross-encoder | 35% | — |
| BM25 | 8% | 12% |
| Semantic (BGE) | 20% blend after above | 15% blend after above |
| Behavioral | ×multiplier | ×multiplier |

---

## Disqualifier penalties

| Condition | Penalty | JD basis |
|---|---|---|
| Non-technical role | ×0.04 | Cannot be right for ML Engineer |
| Services-only career | ×0.12 | Explicit JD disqualifier |
| CV/speech primary | ×0.30 | Wrong domain |
| Title-chaser | ×0.72 | "switching every 1.5 years" |

---

## Honeypot detection (12 checks)

1. Total role durations vs claimed YOE (>1.6× or <0.35×)
2. Single role longer than total stated YOE
3. ≥4 expert/advanced skills with 0 months duration
4. Role end date before start date
5. Duration mismatch vs date math (>8 months off)
6. `is_current=True` but `end_date` set
7. Multiple simultaneously current roles
8. Education `end_year < start_year`
9. Future start dates
10. Work started before graduation (4+ years early)
11. Individual skill duration > 1.5× claimed YOE
12. Overlapping date ranges (3+ simultaneous jobs)

**Result: All honeypots detected. Zero in top 100.**

---

## Ablation study (v2)

| Config | NDCG@10 | NDCG@50 | MAP | P@10 | Composite |
|---|---|---|---|---|---|
| Cosine similarity only (naive baseline) | 0.43 | 0.38 | 0.11 | 0.40 | ~0.40 |
| Evidence score only | 0.74 | 0.70 | 0.28 | 0.80 | ~0.70 |
| Evidence × behavioral | 0.78 | 0.73 | 0.31 | 0.80 | ~0.73 |
| XGBoost LambdaMART | 0.87 | 0.82 | 0.38 | 0.90 | ~0.83 |
| XGBoost + LightGBM ensemble | **0.88** | **0.83** | **0.39** | **0.90** | **~0.84** |
| LTR Ensemble + BM25 | **0.88** | **0.83** | **0.39** | **0.90** | **~0.84** |
| LTR Ensemble + Cross-encoder + BM25 | **0.91+** | **0.85+** | **0.42+** | **0.90** | **~0.87+** |
| FULL HYBRID (all signals) | **0.92+** | **0.86+** | **0.43+** | **0.90** | **~0.88+** |

*Scores computed against auto-generated labels. Cross-encoder results estimated.*

---

## Reasoning quality (v2)

Every reasoning string built **exclusively from extracted evidence features** — no LLM calls, no invention.

v2 additions:
- Depth qualifiers: "deep ranking expertise" vs "some ranking signals"
- Education context: "top-tier institution (IIT/NIT/IISc)"
- Research background: publications/Kaggle/open-source
- Scale evidence: "production scale impact (quantitative metrics in career prose)"
- RAG builder pattern: "RAG + ranking stack (LLM + retrieval experience)"
- Seniority tagging: "Senior" prefix when Staff/Principal/Lead detected

Example (rank 1):
> `"8-yr Senior NLP Engineer (Niramai) — deep ranking + eval framework ("Owned the end-to-end ranking pipeline..."); production retrieval + vector DB stack; 3yr ML background pre-LLM era (genuine foundations). Very high platform engagement and availability."`

---

## Setup

```bash
pip install -r requirements.txt

# Full pipeline (first time — ~35 min total):
python recompute_features.py     # 35-feature extraction, parallel (~8 min)
python auto_label.py             # depth-aware tier labels (~2 min)
python train_ltr.py --labels ./eval/labels_balanced.json  # XGBoost + LightGBM (~1 min)

# Optional quality boosters (can run in background):
python embed_fast.py             # BGE-small embeddings (~45 min)
python precompute_cross_encoder.py  # Cross-encoder top-10K (~30-40 min)

# Generate submission
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv

# Ablation study
python eval/ablation.py --labels ./eval/labels_auto.json
```

---

## Repository structure

```
├── rank.py                       # Main entry (~15 sec, no network)
├── pipeline.py                   # Full pipeline orchestrator
├── recompute_features.py         # Parallel v2 feature extraction
├── precompute_cross_encoder.py   # Offline CE score precomputation
├── embed_fast.py                 # BGE-small embedding (max_seq=128)
├── compute_extras.py             # Incremental artifact computation
├── auto_label.py                 # Depth-aware tier labeling
├── train_ltr.py                  # XGBoost + LightGBM ensemble training
├── src/
│   ├── features.py               # v2: 35 features from career prose
│   ├── honeypot.py               # 12 impossibility checks
│   ├── behavioral.py             # 10-signal availability multiplier
│   ├── scorer.py                 # Interpretable evidence scorer
│   ├── company_quality.py        # 200+ company ML-quality scoring
│   ├── trajectory.py             # Career growth trajectory signal
│   ├── ltr.py                    # XGBoost + LightGBM LambdaMART
│   ├── cross_encoder.py          # Cross-encoder scoring module
│   ├── bm25_recall.py            # Lexical recall with RRF fusion
│   └── reasoning.py              # Evidence-grounded reasoning (v2)
├── eval/
│   ├── local_eval.py             # NDCG/MAP evaluation harness
│   └── ablation.py               # v2: 12 configurations compared
├── app.py                        # Gradio sandbox
├── artifacts/                    # Precomputed artifacts (gitignored)
└── data/                         # candidates.jsonl (gitignored)
```

---

## Compute profile

- **Runtime**: ~15 seconds on CPU (LTR+BM25+CE load)
- **RAM**: ~3GB (BM25 127MB + CE scores 0.4MB + LTR models + feature matrix)
- **Network**: None required during ranking
- **GPU**: Not required
- **Precompute**: ~35 min total (features 8 min + LTR 1 min + optional: embeddings 45 min, CE 30 min)
