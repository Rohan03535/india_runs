"""
Gradio sandbox for Redrob candidate ranking system.

Accepts up to 100 candidate profiles (JSON Lines) as input,
runs the full ranking pipeline, and returns the ranked CSV.

Deploy on HuggingFace Spaces (free tier, CPU runtime).
Requirements: same as requirements.txt + gradio
"""

import json
import csv
import io
import os
import sys
import pickle
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

# Block network during ranking (same constraint as rank.py)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from src.features import extract_features
from src.honeypot import detect_honeypot
from src.behavioral import compute_behavioral_multiplier
from src.scorer import compute_evidence_score
from src.reasoning import generate_reasoning

ARTIFACTS = Path('./artifacts')

JD_QUERY = (
    "Senior AI engineer machine learning ranking retrieval recommendation system "
    "embeddings vector database FAISS Elasticsearch search infrastructure "
    "NDCG MRR MAP evaluation framework offline online A/B testing "
    "production deployment real users at scale Python applied ML product company "
    "learning to rank XGBoost neural ranking cross-encoder bi-encoder "
    "information retrieval hybrid search dense retrieval NLP natural language "
    "recommendation engine collaborative filtering personalization "
    "MLOps model serving model training feature engineering"
)

# Load model once at startup
_model = None

def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(str(ARTIFACTS / 'bge-small'), local_files_only=True)
    return _model


def rank_candidates(jsonl_text: str) -> tuple[str, str]:
    """
    Rank candidates from JSONL input.
    Returns (ranked_csv_string, status_message)
    """
    try:
        # Parse candidates
        candidates = []
        for i, line in enumerate(jsonl_text.strip().split('\n')):
            line = line.strip()
            if not line:
                continue
            try:
                cand = json.loads(line)
                candidates.append(cand)
            except json.JSONDecodeError as e:
                return "", f"Error parsing line {i+1}: {e}"

        if not candidates:
            return "", "No valid candidates found in input."
        if len(candidates) > 100:
            candidates = candidates[:100]
            status = f"⚠️ Trimmed to 100 candidates (submitted {len(candidates)}). "
        else:
            status = ""

        n = len(candidates)

        # Extract features + scores
        all_feats = []
        evidence_scores = np.zeros(n, dtype=np.float32)
        behavioral_mults = np.zeros(n, dtype=np.float32)
        honeypot_flags = np.zeros(n, dtype=bool)
        prose_list = []
        candidate_ids = []

        for i, cand in enumerate(candidates):
            feats = extract_features(cand)
            hp = detect_honeypot(cand)
            beh = compute_behavioral_multiplier(cand.get('redrob_signals', {}))
            ev = compute_evidence_score(feats)

            all_feats.append(feats)
            evidence_scores[i] = ev
            behavioral_mults[i] = beh
            honeypot_flags[i] = hp
            prose_list.append(feats['career_prose'])
            candidate_ids.append(cand['candidate_id'])

        # Embed candidates + JD
        model = _get_model()
        all_prose = [JD_QUERY] + prose_list
        all_emb = model.encode(all_prose, normalize_embeddings=True, convert_to_numpy=True)
        jd_vec = all_emb[0]
        cand_emb = all_emb[1:]

        cosine_sim = (cand_emb @ jd_vec + 1) / 2

        # Combined score
        combined = (0.65 * evidence_scores + 0.35 * cosine_sim) * behavioral_mults
        combined[honeypot_flags] = 0.0

        # Sort with tie-break
        sort_keys = [(-combined[i], candidate_ids[i]) for i in range(n)]
        ranked_indices = sorted(range(n), key=lambda i: sort_keys[i])

        top_k = min(n, 100)
        rows = []
        for rank_pos, idx in enumerate(ranked_indices[:top_k], start=1):
            cid = candidate_ids[idx]
            score = float(combined[idx])
            reasoning = generate_reasoning(
                all_feats[idx], float(evidence_scores[idx]),
                float(behavioral_mults[idx]), rank_pos, float(cosine_sim[idx])
            )
            rows.append({
                'candidate_id': cid,
                'rank': rank_pos,
                'score': round(score, 4),
                'reasoning': reasoning,
            })

        # Write CSV
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
        writer.writeheader()
        writer.writerows(rows)
        csv_str = out.getvalue()

        honeypot_count = int(honeypot_flags.sum())
        status += (f"✅ Ranked {top_k} candidates. "
                   f"Honeypots detected: {honeypot_count}. "
                   f"Top score: {float(combined[ranked_indices[0]]):.4f}")

        return csv_str, status

    except Exception as e:
        import traceback
        return "", f"Error: {e}\n{traceback.format_exc()}"


# Load sample for the demo
def _load_sample():
    sample_path = Path('./data/sample_candidates.json')
    if not sample_path.exists():
        # Try the bundle path
        bundle = Path('C:/Users/Rohan/Downloads/[PUB] India_runs_data_and_ai_challenge/'
                      '[PUB] India_runs_data_and_ai_challenge/'
                      'India_runs_data_and_ai_challenge/sample_candidates.json')
        if bundle.exists():
            with open(bundle) as f:
                cands = json.load(f)
        else:
            return ""
    else:
        with open(sample_path) as f:
            cands = json.load(f)
    return '\n'.join(json.dumps(c) for c in cands[:10])


SAMPLE_INPUT = _load_sample()

with gr.Blocks(title="Redrob Candidate Ranker") as demo:
    gr.Markdown("""
    # Redrob Intelligent Candidate Discovery

    Paste up to 100 candidate profiles in JSON Lines format (one JSON per line).
    The system ranks them for the Redrob Senior AI Engineer job description.

    **Pipeline**: Evidence scoring → Semantic recall (BGE-small) → Honeypot filter → Behavioral multiplier
    """)

    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(
                label="Candidate profiles (JSON Lines, one per line)",
                placeholder='{"candidate_id": "CAND_0000001", "profile": {...}, ...}',
                lines=15,
                value=SAMPLE_INPUT,
            )
            btn = gr.Button("Rank Candidates", variant="primary")
        with gr.Column():
            status_box = gr.Textbox(label="Status", lines=2)
            out_csv = gr.Textbox(label="Ranked CSV output", lines=20)

    btn.click(rank_candidates, inputs=[inp], outputs=[out_csv, status_box])

    gr.Markdown("""
    **Scoring components:**
    - Domain fit (retrieval/ranking/recsys/embeddings/vectordb): 30%
    - Evaluation framework (NDCG/MRR/A-B): 22%
    - Production deployment: 18%
    - Pre-LLM ML experience: 15%
    - Product company tenure: 10%
    - Experience band (5-9yr): 5%

    Disqualifiers: IT-services-only career (×0.12), non-technical role (×0.04),
    CV/speech primary (×0.30), title-chaser (×0.72).
    """)

if __name__ == '__main__':
    demo.launch()
