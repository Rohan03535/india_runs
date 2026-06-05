# Redrob Intelligent Candidate Discovery — Ranking System

## Reproduce command

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
```

Runs in under 5 minutes on a 16GB CPU machine with no network access.

## Architecture

### The core thesis

This is a **rules-replication problem**, not a semantic-similarity problem.

The ground truth was built by humans applying the explicit rules in the JD (disqualifiers, must-haves, behavioral signals). To match that ground truth you must *replicate the reasoning*, not embed-and-sort. Embeddings serve **recall** only — surfacing candidates whose prose doesn't use the expected buzzwords. The actual **ranking** is decided by structured evidence from career prose.

Proof from the data:
- Candidates with dense AI keyword skill-lists but DevOps/marketing career histories are JD-named disqualifiers
- Candidates whose career prose demonstrates shipping ranking/recsys systems score high even without the expected keywords
- A cosine-only ranker inverts these two groups and drags honeypots into the top 100

### Pipeline (4 stages)

```
100,000 candidates
      │
      ▼  Stage A — Evidence scoring (precomputed)
      │  Rule-based feature extraction from CAREER PROSE (not skills array)
      │  → domain_fit, eval_framework, prod_deploy, pre_llm_ml, prod_co, experience
      │  → disqualifier penalties (services_only, nontech, cv_speech_primary, title_chaser)
      ▼
      │  Stage B — Semantic recall (BGE-small-en-v1.5)
      │  Precomputed 100K embeddings. One JD forward pass at ranking time.
      │  Cosine similarity as secondary signal (catches hidden gems)
      ▼
      │  Stage C — Honeypot / impossibility filter
      │  Internal consistency checks → impossible profiles forced to rank floor
      ▼
      │  Stage D — Behavioral availability multiplier
      │  last_active_date, recruiter_response_rate, open_to_work_flag,
      │  interview_completion_rate, notice_period_days, verification signals
      ▼
  final_score = (0.65 × evidence + 0.35 × cosine_sim) × behavioral_mult
```

### Scoring weights (evidence score)

| Component | Weight | JD basis |
|---|---|---|
| Domain fit (retrieval/ranking/recsys/embeddings/vectordb) | 0.30 | "own the intelligence layer — ranking, retrieval, matching" |
| Evaluation framework (NDCG/MRR/A-B/offline-online) | 0.22 | "if you've never thought about how to evaluate a ranking system rigorously, this role will be very painful" |
| Production deployment | 0.18 | "shipped at least one end-to-end ranking/search/rec system to real users" |
| Pre-LLM ML experience | 0.15 | "understood retrieval and ranking before it became fashionable" |
| Product company tenure | 0.10 | Explicit JD disqualifier: "only worked at consulting firms" |
| Experience band (5–9yr) | 0.05 | "5–9 years (soft range)" |

### Disqualifier penalties

| Condition | Multiplier | JD basis |
|---|---|---|
| Non-technical role (HR/Marketing/Accounting/etc.) | ×0.04 | Implicit: these roles can never be right |
| Entire career at IT services (TCS/Infosys/Wipro/etc.) | ×0.12 | Explicit named disqualifier |
| CV/speech primary, no NLP/IR | ×0.30 | "people whose primary expertise is computer vision, speech, or robotics" |
| Title-chaser (avg tenure < 18mo, ≥4 companies) | ×0.72 | "switching companies every 1.5 years" |

### Honeypot detection

Catches impossible profiles via 8 consistency checks:
1. Total role durations vs claimed YOE (>1.6× or <0.35×)
2. Single role longer than stated total career
3. ≥4 expert/advanced skills with 0 months duration
4. Role end date before start date
5. is_current=True but end_date set
6. Multiple simultaneously current roles
7. Education end year before start year
8. Future start dates

### Behavioral multiplier

Multiplicative factor [0.3, 1.4] computed from:
- `last_active_date` recency (>1 year inactive → 0.33×)
- `open_to_work_flag` (±12%)
- `recruiter_response_rate` (0.45 to 1.0 scale)
- `interview_completion_rate` (0.80 to 1.05 scale)
- `notice_period_days` (JD prefers sub-30; 90+ → 0.72×)
- Verification signals (email, phone, LinkedIn)
- `saved_by_recruiters_30d` (demand signal)

### Reasoning generation

Every reasoning string is built **from the extracted evidence features only** — no LLM calls, no invention. This guarantees:
- No hallucination (every claim traceable to profile)
- Rank consistency (tone matches position)
- Variation (structured from each candidate's actual signals)
- Specificity (uses verbatim quotes from career prose)

## Setup

```bash
pip install -r requirements.txt

# Copy candidates.jsonl to data/
cp /path/to/candidates.jsonl ./data/

# Precompute (run once, ~30-40 min on CPU, generates artifacts/)
python precompute.py --candidates ./data/candidates.jsonl

# Rank (≤5 min, no network, CPU only)
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv

# Validate
python validate_submission.py submission.csv
```

## Offline evaluation

```bash
# Label a sample of candidates interactively
python eval/local_eval.py --mode label --candidates ./data/candidates.jsonl --labels ./eval/labels.json

# Score your submission against labels
python eval/local_eval.py --mode score --submission ./submission.csv --labels ./eval/labels.json

# Ablation study (compare pipeline components)
python eval/local_eval.py --mode ablation --candidates ./data/candidates.jsonl --labels ./eval/labels.json --artifacts ./artifacts
```

## Compute environment

- Platform: CPU only (Intel/AMD x86-64)
- RAM: 16 GB
- Python: 3.10+
- Disk for artifacts: ~700 MB (embeddings 154 MB + features ~400 MB + model ~90 MB)
- Ranking step runtime: ~45-60 seconds on 16GB CPU

## Repository structure

```
├── rank.py                  # Main entry point (≤5 min, no network)
├── precompute.py            # Offline precomputation (unlimited time)
├── src/
│   ├── features.py          # Evidence feature extraction from career prose
│   ├── honeypot.py          # Impossibility / fabricated profile detection
│   ├── behavioral.py        # Behavioral availability multiplier
│   ├── scorer.py            # Interpretable weighted evidence scorer
│   └── reasoning.py         # Evidence → reasoning string generation
├── eval/
│   └── local_eval.py        # Offline NDCG/MAP evaluation harness
├── artifacts/               # Precomputed artifacts (gitignored)
│   ├── candidate_ids.pkl
│   ├── evidence_scores.npy
│   ├── behavioral_mults.npy
│   ├── honeypot_flags.npy
│   ├── features.pkl
│   ├── embeddings.npy
│   └── bge-small/           # Local model weights
├── data/                    # candidates.jsonl (gitignored)
├── requirements.txt
└── submission_metadata.yaml
```
