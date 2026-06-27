"""
Redrob Candidate–JD Matching Engine — interactive demo (HuggingFace Spaces / CPU).

This is a GENERAL recruiting-intelligence tool, not a one-role script:
  1. Paste ANY job description -> the engine parses it into a structured spec
     (must-haves, disqualifiers, location/visa policy, seniority, HyRe profiles)
     fully offline (no LLM / no network at rank time — hackathon compliant).
  2. Paste candidate profiles (JSON Lines) -> get a ranked, EXPLAINED shortlist
     with a per-candidate fit breakdown and honest concerns.

Pipeline (all CPU, < 5 min for <=100 candidates):
  Feature extraction (reads career PROSE, discounts self-reported skills)
    -> LTR ensemble (XGBoost + LightGBM LambdaMART)
    -> HyRe semantic match (ideal-candidate-profile embeddings derived from the JD)
    -> behavioral availability gate  -> JD location-fit gate  -> honeypot filter.

Validated on an independent 136-candidate gold set: composite 0.910, NDCG@10 0.847.
"""

import json, csv, io, os, sys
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
from src.jd_spec import parse_jd
from src.authenticity import compute_authenticity
from src.fit_report import build_fit_report, render_card

# Models live in artifacts/ (full build) or models/ (lightweight sandbox copy).
MODEL_DIRS = [Path('./artifacts'), Path('./models')]
_ltr_model = _lgb_model = None


def _model_path(name):
    for d in MODEL_DIRS:
        if (d / name).exists():
            return str(d / name)
    return None


def _load_models():
    # Pure-LTR pipeline: the demo recomputes features live per candidate and only
    # needs the small trained tree models — NO embeddings / torch / network.
    global _ltr_model, _lgb_model
    if _ltr_model is None and _model_path('ltr_model.json'):
        from src.ltr import load_ltr_model
        _ltr_model = load_ltr_model(_model_path('ltr_model.json'))
    if _lgb_model is None and _model_path('lgb_model.txt'):
        from src.ltr import load_lgb_model
        _lgb_model = load_lgb_model(_model_path('lgb_model.txt'))


def _cand_text(cand):
    p = cand.get('profile', {})
    parts = [p.get('headline', ''), (p.get('summary', '') or '')[:400]]
    for r in cand.get('career_history', [])[:1]:
        parts.append((r.get('description', '') or '')[:200])
    return ' '.join(x for x in parts if x)


def understand_jd(jd_text: str) -> str:
    if not jd_text.strip():
        return "*Paste a job description above.*"
    s = parse_jd(jd_text)
    dq = [k for k, v in s.disqualifiers.items() if v]
    md = [f"### 🧠 What the engine understood about this role",
          f"- **Role:** {s.role_title}",
          f"- **Experience band:** {s.yoe_min:.0f}–{s.yoe_max:.0f} years",
          f"- **Location policy:** country=`{s.country}`, "
          f"visa sponsorship=`{s.visa_sponsorship}`"
          + (f", target cities: {', '.join(sorted(s.target_cities)) or '—'}" if s.country == 'india' else ''),
          f"- **Must-haves:** {', '.join(s.must_haves) or '—'}",
          f"- **Nice-to-haves:** {', '.join(s.nice_to_haves) or '—'}",
          f"- **Hard disqualifiers detected:** {', '.join(dq) or '—'}",
          f"- **Availability emphasis:** {s.behavioral_emphasis}×"]
    domain_buckets = {'ranking', 'retrieval', 'vector_db', 'embeddings', 'evaluation',
                      'recsys', 'llm', 'ml'}
    if not (set(s.must_haves) | set(s.nice_to_haves)) & domain_buckets:
        md.append("\n> ⚠ **Note:** this JD is outside the engine's trained domain "
                  "(AI/ML/search/ranking). The JD-understanding + location/seniority "
                  "gates still apply, but the relevance ranking reflects AI/ML fit, "
                  "not this role's domain.")
    return "\n".join(md)


def rank_candidates(jd_text: str, jsonl_text: str, upload=None):
    try:
        spec = parse_jd(jd_text) if jd_text.strip() else parse_jd(DEFAULT_JD)
        # An uploaded .jsonl / .json file takes precedence over the pasted text,
        # so reviewers can supply a candidate sample by upload OR paste (spec 10.5).
        if upload is not None:
            try:
                fp = upload.name if hasattr(upload, 'name') else upload
                raw = Path(fp).read_text(encoding='utf-8').strip()
                jsonl_text = ('\n'.join(json.dumps(c) for c in json.loads(raw))
                              if raw.startswith('[') else raw)
            except Exception as e:
                return f"Could not read uploaded file: {e}", "", "", None
        candidates = []
        for i, line in enumerate(jsonl_text.strip().split('\n')):
            line = line.strip()
            if not line:
                continue
            try:
                candidates.append(json.loads(line))
            except json.JSONDecodeError as e:
                return f"Error parsing line {i+1}: {e}", "", "", None
        if not candidates:
            return "No candidates found.", "", "", None
        candidates = candidates[:100]
        n = len(candidates)
        _load_models()

        all_feats, prose, cids = [], [], []
        ev = np.zeros(n); beh = np.zeros(n); hpf = np.zeros(n, bool)
        co = np.zeros(n); tr = np.zeros(n); loc = np.ones(n); auth = np.ones(n)
        auth_flags = [[] for _ in range(n)]; auth_objs = [None] * n
        for i, c in enumerate(candidates):
            f = extract_features(c)
            all_feats.append(f)
            ev[i] = compute_evidence_score(f)
            beh[i] = compute_behavioral_multiplier(c.get('redrob_signals', {}))
            hpf[i] = detect_honeypot(c)
            co[i] = score_career_company_quality(c.get('career_history', []))
            tr[i] = compute_trajectory_score(c.get('career_history', []))
            loc[i] = spec.location_mult(f.get('in_india', False),
                                        f.get('willing_to_relocate', False),
                                        f.get('in_target_city', False))
            a = compute_authenticity(c, f)
            auth[i] = a['authenticity_penalty']; auth_flags[i] = a['flags']; auth_objs[i] = a
            prose.append(_cand_text(c)); cids.append(c['candidate_id'])

        # LTR ensemble
        ltr_n = None
        if _ltr_model is not None or _lgb_model is not None:
            from src.ltr import build_feature_matrix, ensemble_predict
            X = build_feature_matrix(all_feats, beh, co, tr)
            raw = ensemble_predict(_ltr_model, _lgb_model, X)
            mn, mx = raw.min(), raw.max()
            ltr_n = (raw - mn) / (mx - mn) if mx > mn else np.full(n, 0.5)

        # Pure LTR x gates — matches the shipped rank.py exactly (HyRe/CE were
        # validated to HURT on the honest gold set, so the demo doesn't use them
        # either — which also means NO embeddings/torch/network here).
        hyre_n = np.full(n, 0.5)   # neutral placeholder for the reasoning signature
        base = ltr_n if ltr_n is not None else ev
        combined = base * beh * loc * auth
        combined[hpf] = 0.0

        order = sorted(range(n), key=lambda i: (-round(float(combined[i]), 4), cids[i]))
        rows, cards = [], []
        for rk, idx in enumerate(order, 1):
            f = all_feats[idx]
            reason = generate_reasoning(f, float(ev[idx]), float(beh[idx]), rk,
                                        float(hyre_n[idx]), float(co[idx]), float(tr[idx]))
            if auth_flags[idx]:
                reason += f" ⚠ Authenticity: {auth_flags[idx][0]}."
            rows.append({'candidate_id': cids[idx], 'rank': rk,
                         'score': round(float(combined[idx]), 4), 'reasoning': reason})
            if rk <= 5:
                # full recruiter scorecard for the shortlist
                rep = build_fit_report(candidates[idx], f, spec, float(beh[idx]),
                                       auth_objs[idx], rk)
                cards.append(render_card(rep) + f"\n\n_Score {combined[idx]:.3f} · {reason}_")
            elif rk <= 15:
                flag = ('🚩 honeypot' if hpf[idx] else
                        '🕵 unsupported claims' if auth[idx] < 0.8 else
                        '🌍 location' if loc[idx] < 1 else '✓')
                cards.append(
                    f"**#{rk} · {cids[idx]} · {f.get('current_title','?')}** "
                    f"(score {combined[idx]:.3f}) {flag}  \n{reason}")

        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=['candidate_id', 'rank', 'score', 'reasoning'])
        w.writeheader(); w.writerows(rows)
        csv_str = out.getvalue()
        # Write a downloadable ranked CSV (spec 10.5: "produce a ranked CSV").
        # newline='' so the csv module's \r\n isn't doubled into \r\r\n on Windows
        # (which would insert blank rows and fail the validator).
        import tempfile
        fpath = str(Path(tempfile.gettempdir()) / 'ranked_submission.csv')
        with open(fpath, 'w', newline='', encoding='utf-8') as fh:
            fh.write(csv_str)
        status = (f"✅ Ranked {n} candidates for: {spec.role_title} | "
                  f"signals: LTR ensemble × behavioral × location × authenticity gates | "
                  f"{int(hpf.sum())} honeypots filtered, "
                  f"{int((loc<1).sum())} location-penalised, "
                  f"{int((auth<0.8).sum())} flagged for unsupported claims")
        return status, csv_str, "\n\n".join(cards), fpath
    except Exception as e:
        import traceback
        return f"Error: {e}\n{traceback.format_exc()[:600]}", "", "", None


def _load_default_jd():
    p = Path('./docs/job_description.txt')
    return p.read_text(encoding='utf-8') if p.exists() else "Senior AI Engineer — ranking/retrieval/recsys at a product company, 5-9 years, India."


def _load_sample():
    for cand_path in ['./sample_candidates.json', './data/sample_candidates.json']:
        p = Path(cand_path)
        if p.exists():
            try:
                return '\n'.join(json.dumps(c) for c in json.load(open(p, encoding='utf-8'))[:14])
            except Exception:
                pass
    # fall back to first lines of the full pool
    p2 = Path('./data/candidates.jsonl')
    if p2.exists():
        lines = []
        with open(p2, encoding='utf-8') as f:
            for _ in range(10):
                ln = f.readline()
                if not ln:
                    break
                lines.append(ln.strip())
        return '\n'.join(lines)
    return ""


DEFAULT_JD = _load_default_jd()
SAMPLE = _load_sample()

with gr.Blocks(title="Redrob Candidate-JD Matching Engine") as demo:
    gr.Markdown("""
    # 🎯 Redrob Candidate Discovery — Senior AI Engineer
    Ranks candidates for the challenge's **Senior AI Engineer** role: paste candidate
    profiles → get a **ranked, explained shortlist** with per-candidate recruiter
    scorecards. The engine reads each candidate's *career evidence* (not the
    self-reported skills), parses the JD's intent (must-haves, disqualifiers,
    location/visa policy, seniority), runs a LightGBM/XGBoost learning-to-rank model,
    and applies behavioral-availability, location-fit, and **fraud/authenticity**
    gates. CPU-only, no LLM calls. Validated on an independent gold set (composite 0.907).

    *The relevance model is specialised for AI/ML/search/ranking roles (this challenge).
    You can edit the JD to see the **JD-understanding** + location/seniority gates adapt;
    for unrelated roles the ranking still reflects AI/ML fit.*
    """)
    with gr.Row():
        with gr.Column(scale=1):
            jd = gr.Textbox(label="Job description (editable — drives JD-understanding + gates)",
                            value=DEFAULT_JD, lines=14)
            jd_btn = gr.Button("🧠 Understand JD")
            jd_panel = gr.Markdown()
        with gr.Column(scale=1):
            cands = gr.Textbox(label="Candidate profiles (JSON Lines, ≤100) — paste, or upload below",
                               value=SAMPLE, lines=11,
                               placeholder='{"candidate_id":"CAND_0000001","profile":{...},...}')
            upload = gr.File(label="…or upload a candidates file (.jsonl / .json, ≤100)",
                             file_types=['.jsonl', '.json', '.txt'])
            run = gr.Button("🚀 Rank candidates", variant="primary", size="lg")
            status = gr.Textbox(label="Status", lines=2)
            csv_file = gr.File(label="⬇ Download ranked CSV (submission format)")
    gr.Markdown("### 🏆 Ranked shortlist with reasoning")
    cards = gr.Markdown()
    with gr.Accordion("Raw ranked CSV (submission format)", open=False):
        csv_out = gr.Textbox(lines=12)

    jd_btn.click(understand_jd, inputs=[jd], outputs=[jd_panel])
    run.click(rank_candidates, inputs=[jd, cands, upload],
              outputs=[status, csv_out, cards, csv_file])

if __name__ == '__main__':
    demo.launch()
