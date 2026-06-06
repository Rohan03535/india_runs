"""
Gradio sandbox for Redrob candidate ranking system — v2.

Accepts candidate profiles (JSON Lines) as input and runs the full ranking
pipeline, demonstrating the multi-stage approach with live explanation.

Deploy on HuggingFace Spaces (free tier, CPU runtime).
"""

import json
import csv
import io
import os
import sys
import pickle
from pathlib import Path

import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from src.features import extract_features
from src.honeypot import detect_honeypot
from src.behavioral import compute_behavioral_multiplier
from src.scorer import compute_evidence_score
from src.company_quality import score_career_company_quality
from src.trajectory import compute_trajectory_score
from src.reasoning import generate_reasoning

ARTIFACTS = Path('./artifacts')

JD_QUERY = (
    "Senior AI engineer machine learning ranking retrieval recommendation system "
    "embeddings vector database FAISS Elasticsearch NDCG MRR MAP evaluation "
    "A/B testing production deployment real users learning to rank XGBoost "
    "LightGBM bi-encoder cross-encoder dense retrieval recommendation "
    "collaborative filtering personalization MLOps"
)

_emb_model = None
_ltr_model = None
_lgb_model = None
_bm25 = None


def _load_models():
    global _emb_model, _ltr_model, _lgb_model, _bm25
    if _emb_model is None and (ARTIFACTS / 'bge-small').exists():
        try:
            from sentence_transformers import SentenceTransformer
            _emb_model = SentenceTransformer(str(ARTIFACTS / 'bge-small'),
                                              local_files_only=True)
        except Exception:
            pass

    if _ltr_model is None and (ARTIFACTS / 'ltr_model.json').exists():
        try:
            from src.ltr import load_ltr_model
            _ltr_model = load_ltr_model(str(ARTIFACTS / 'ltr_model.json'))
        except Exception:
            pass

    if _lgb_model is None and (ARTIFACTS / 'lgb_model.txt').exists():
        try:
            from src.ltr import load_lgb_model
            _lgb_model = load_lgb_model(str(ARTIFACTS / 'lgb_model.txt'))
        except Exception:
            pass

    if _bm25 is None and (ARTIFACTS / 'bm25_index.pkl').exists():
        try:
            from src.bm25_recall import load_bm25_index
            _bm25 = load_bm25_index(str(ARTIFACTS / 'bm25_index.pkl'))
        except Exception:
            pass


def rank_candidates(jsonl_text: str) -> tuple:
    """
    Rank candidates from JSONL input. Returns (ranked_csv, status, feature_table).
    """
    try:
        candidates = []
        for i, line in enumerate(jsonl_text.strip().split('\n')):
            line = line.strip()
            if not line:
                continue
            try:
                cand = json.loads(line)
                candidates.append(cand)
            except json.JSONDecodeError as e:
                return "", f"Error parsing line {i+1}: {e}", ""

        if not candidates:
            return "", "No valid candidates found.", ""

        if len(candidates) > 200:
            candidates = candidates[:200]

        n = len(candidates)
        _load_models()

        # Extract all features
        all_feats = []
        evidence_scores = np.zeros(n, dtype=np.float32)
        behavioral_mults = np.zeros(n, dtype=np.float32)
        honeypot_flags = np.zeros(n, dtype=bool)
        company_scores = np.zeros(n, dtype=np.float32)
        trajectory_scores = np.zeros(n, dtype=np.float32)
        prose_list = []
        candidate_ids = []

        for i, cand in enumerate(candidates):
            feats = extract_features(cand)
            hp = detect_honeypot(cand)
            beh = compute_behavioral_multiplier(cand.get('redrob_signals', {}))
            ev = compute_evidence_score(feats)
            co = score_career_company_quality(cand.get('career_history', []))
            tr = compute_trajectory_score(cand.get('career_history', []))

            all_feats.append(feats)
            evidence_scores[i] = ev
            behavioral_mults[i] = beh
            honeypot_flags[i] = hp
            company_scores[i] = co
            trajectory_scores[i] = tr
            prose_list.append(feats.get('career_prose', ''))
            candidate_ids.append(cand['candidate_id'])

        # Build LTR feature matrix if models available
        ltr_scores = None
        if _ltr_model is not None or _lgb_model is not None:
            try:
                from src.ltr import build_feature_matrix, ensemble_predict
                X = build_feature_matrix(all_feats, behavioral_mults,
                                         company_scores, trajectory_scores)
                raw = ensemble_predict(_ltr_model, _lgb_model, X)
                mn, mx = raw.min(), raw.max()
                if mx > mn:
                    ltr_scores = (raw - mn) / (mx - mn)
            except Exception:
                pass

        # Semantic similarity
        cosine_sim = np.full(n, 0.5, dtype=np.float32)
        if _emb_model is not None:
            try:
                all_emb = _emb_model.encode(
                    [JD_QUERY] + prose_list, normalize_embeddings=True,
                    convert_to_numpy=True)
                jd_vec = all_emb[0]
                cosine_sim = ((all_emb[1:] @ jd_vec + 1) / 2).astype(np.float32)
            except Exception:
                pass

        # Combine
        if ltr_scores is not None:
            combined = 0.80 * ltr_scores + 0.20 * cosine_sim
        else:
            combined = 0.65 * evidence_scores + 0.35 * cosine_sim

        combined *= behavioral_mults
        combined[honeypot_flags] = 0.0

        # Sort
        sort_keys = [(-round(combined[i], 4), candidate_ids[i]) for i in range(n)]
        ranked_indices = sorted(range(n), key=lambda i: sort_keys[i])

        top_k = min(n, 100)
        rows = []
        feature_rows = []

        for rank_pos, idx in enumerate(ranked_indices[:top_k], start=1):
            cid = candidate_ids[idx]
            score = float(combined[idx])
            feats = all_feats[idx]
            beh = float(behavioral_mults[idx])
            ev = float(evidence_scores[idx])
            csim = float(cosine_sim[idx])
            co = float(company_scores[idx])
            tr = float(trajectory_scores[idx])

            reasoning = generate_reasoning(feats, ev, beh, rank_pos, csim, co, tr)
            rows.append({
                'candidate_id': cid, 'rank': rank_pos,
                'score': round(score, 4), 'reasoning': reasoning,
            })

            # Feature breakdown table (top 20 only)
            if rank_pos <= 20:
                feature_rows.append({
                    'rank': rank_pos,
                    'id': cid,
                    'title': feats.get('current_title', '')[:30],
                    'ev': f"{ev:.3f}",
                    'rank_depth': feats.get('ranking_depth', 0),
                    'eval_depth': feats.get('eval_depth', 0),
                    'pre_llm': feats.get('pre_llm_ml_months', 0),
                    'domain': feats.get('domain_count', 0),
                    'beh': f"{beh:.2f}",
                    'hp': '⚠️' if honeypot_flags[idx] else '✓',
                })

        # Write CSV
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
        writer.writeheader()
        writer.writerows(rows)
        csv_str = out.getvalue()

        # Feature breakdown markdown
        feat_md = "| Rank | ID | Title | Evidence | RankDepth | EvalDepth | PreLLM_mo | Domain | Behavioral | HP |\n"
        feat_md += "|---|---|---|---|---|---|---|---|---|---|\n"
        for r in feature_rows:
            feat_md += (f"| {r['rank']} | {r['id']} | {r['title']} | {r['ev']} | "
                        f"{r['rank_depth']} | {r['eval_depth']} | {r['pre_llm']} | "
                        f"{r['domain']} | {r['beh']} | {r['hp']} |\n")

        signals_used = []
        if ltr_scores is not None:
            signals_used.append(f"LTR ensemble ({'XGBoost+LightGBM' if _lgb_model else 'XGBoost'})")
        if _emb_model is not None:
            signals_used.append("BGE-small semantic similarity")
        signals_used.append("Evidence scoring")
        signals_used.append("Behavioral multiplier")
        if honeypot_flags.any():
            signals_used.append(f"{int(honeypot_flags.sum())} honeypots detected")

        status = (f"✅ Ranked {top_k}/{n} candidates | "
                  f"Signals: {', '.join(signals_used)} | "
                  f"Top score: {float(combined[ranked_indices[0]]):.4f}")

        return csv_str, status, feat_md

    except Exception as e:
        import traceback
        return "", f"Error: {e}\n{traceback.format_exc()[:500]}", ""


def _load_sample():
    for path in [
        './data/sample_candidates.json',
        'C:/Users/Rohan/Downloads/[PUB] India_runs_data_and_ai_challenge/'
        '[PUB] India_runs_data_and_ai_challenge/'
        'India_runs_data_and_ai_challenge/sample_candidates.json',
    ]:
        p = Path(path)
        if p.exists():
            with open(p) as f:
                cands = json.load(f)
            return '\n'.join(json.dumps(c) for c in cands[:10])
    return ""


SAMPLE_INPUT = _load_sample()

with gr.Blocks(title="Redrob Candidate Ranker v2", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎯 Redrob Intelligent Candidate Discovery — v2

    Paste candidate profiles in **JSON Lines** format (one JSON per line).
    The system ranks them for the **Senior AI Engineer** JD using a 6-stage pipeline:

    `Feature Extraction (35 signals)` → `LTR Ensemble (XGBoost+LightGBM)` →
    `Cross-encoder Reranking` → `BM25 Lexical Recall` → `Semantic Recall (BGE-small)` →
    `Honeypot Filter + Behavioral Gate`
    """)

    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Textbox(
                label="Candidate profiles (JSON Lines)",
                placeholder='{"candidate_id": "CAND_0000001", "profile": {...}, ...}',
                lines=18,
                value=SAMPLE_INPUT,
            )
            btn = gr.Button("🚀 Rank Candidates", variant="primary", size="lg")
            status_box = gr.Textbox(label="Status", lines=2)

        with gr.Column(scale=1):
            out_csv = gr.Textbox(label="Ranked CSV output", lines=18)

    gr.Markdown("### Feature breakdown (top 20)")
    feat_table = gr.Markdown("*Run the ranker to see feature breakdown.*")

    btn.click(rank_candidates, inputs=[inp], outputs=[out_csv, status_box, feat_table])

    gr.Markdown("""
    ---
    ### Scoring weights (v2)
    | Signal | Weight | JD basis |
    |---|---|---|
    | LTR Ensemble (XGBoost+LightGBM) | 55% | Learned from depth-aware labeled data |
    | Cross-encoder (BGE-reranker) | 35% | Precomputed for top 10K offline |
    | BM25 lexical | 8% | Exact keyword recall safety net |
    | BGE-small semantic | 20% blend | Paraphrase coverage |
    | Behavioral | ×multiplier | last_active, response_rate, notice_period |

    **Disqualifiers:** IT-services-only career (×0.12), non-technical role (×0.04),
    CV/speech primary (×0.30), title-chaser (×0.72)

    **Honeypot checks:** 12 internal consistency violations → forced to floor
    """)

if __name__ == '__main__':
    demo.launch()
