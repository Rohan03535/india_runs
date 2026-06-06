# Next Steps — India Runs Hackathon (19 days remaining)

## DONE TODAY (v2)
- [x] 36-feature LTR (depth features, edu quality, research, LLM+IR, TF-IDF)
- [x] XGBoost + LightGBM ensemble training
- [x] Cross-encoder precompute running (~BAAI/bge-reranker-base)
- [x] TF-IDF fast semantic signal precomputed
- [x] Ablation study: NDCG@10=0.94, T5-Recall=1.0
- [x] Valid submission.csv generated

## RUNNING RIGHT NOW
- **Cross-encoder** (PID 22868): scoring top-5K candidates with bge-reranker-base
  - Check progress: `Get-Content ce_err.txt -Tail 3`
  - Expected finish: ~2 hours from session start
  - When done: `python rank.py ... --out submission.csv` → regenerate
- **CV check** (running): 5-fold cross-validation

## NEXT SESSION: After CE finishes
```bash
# 1. Verify CE results
python -c "import numpy as np; s = np.load('./artifacts/ce_scores.npy'); print('CE scored:', (s>0).sum(), 'max:', s.max())"

# 2. Regenerate submission with CE blend
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv

# 3. Run ablation
python eval/ablation.py --labels ./eval/labels_auto.json
```

## HIGH PRIORITY (next 3 days)
1. **Regenerate with CE** — should boost NDCG@10 by +0.03-0.05
2. **Run embeddings overnight** — `python embed_optimized.py` (3-4 hrs, can checkpoint)
3. **Fill submission_metadata.yaml** — team name, email, GitHub, HuggingFace Space
4. **Deploy HuggingFace Space** — upload app.py + artifacts to HuggingFace

## MEDIUM PRIORITY (days 4-10)
5. **Better auto-labels v3** — add CE scores as a labeling signal
   - Candidates with high CE scores → should be tier-5/4
   - Re-label and retrain LTR with CE-informed labels
6. **Improve BM25** — add more domain-specific query terms
7. **Add more features**:
   - `pre_llm_domain_months`: months in specifically ranking/recsys/retrieval before 2022
   - `has_top_company_ml`: worked at Swiggy/Zomato/Flipkart for ML (not just any company)
   - `recent_domain_activity`: last role was ML/IR focused (vs. recent career change)
8. **SHAP report** — after updating shap to compatible version
9. **Better reasoning** — use CE score to add confidence signal in reasoning string

## LOW PRIORITY (days 10-18)
10. **Cross-validation** — hold out 20% of labels, measure generalization
11. **Hyperparameter grid search** — tune n_estimators, max_depth, lr
12. **LightGBM-only model** — test if it generalizes better than ensemble
13. **Presentation deck** — use ablation numbers, architecture diagram
14. **GitHub repo cleanup** — clean up temp files, update README
15. **HuggingFace Space demo** — make app.py work end-to-end for judges

## CRITICAL CHECKLIST BEFORE SUBMISSION
- [ ] submission_metadata.yaml: fill in real team info
- [ ] sandbox_link: deploy HuggingFace Space and get URL  
- [ ] github_repo: create public repo
- [ ] Run `python validate_submission.py submission.csv` — must say "valid"
- [ ] Verify 0 honeypots in top-100
- [ ] Verify T5-Recall = 1.0 (all known tier-5 in top-100)
- [ ] Verify runtime < 5 minutes (`python rank.py` timing)

## COMMANDS REFERENCE
```bash
# Full pipeline (from scratch, ~35 min):
python pipeline.py

# Quick retrain (keep features, just retrain LTR):
python train_ltr.py --labels ./eval/labels_balanced.json
python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv

# Ablation:
python eval/ablation.py --labels ./eval/labels_auto.json

# SHAP analysis:
python explain_top_candidates.py

# CE precompute (if stopped):
python precompute_cross_encoder.py --top-k 5000 --no-download --batch-size 16

# Embeddings (overnight):
python embed_optimized.py
```
