"""
make_sandbox.py — assemble a self-contained ./sandbox/ folder that deploys as a
HuggingFace Space (or any host) with ONE upload. Run this, then push ./sandbox to
a new HF Space (SDK: Gradio). Regenerate before submitting so it never drifts.

The sandbox is lightweight: the demo recomputes features live for the uploaded
candidates and loads only the small trained tree models — no embeddings, no torch,
no network, no 1.8 GB artifacts. Runs a <=100-candidate sample well under 5 min.
"""
import shutil
from pathlib import Path

ROOT = Path('.')
SB = Path('./sandbox')

SRC_MODULES = [
    'features.py', 'jd_spec.py', 'ltr.py', 'behavioral.py', 'authenticity.py',
    'fit_report.py', 'honeypot.py', 'company_quality.py', 'trajectory.py',
    'scorer.py', 'reasoning.py', '__init__.py',
]

SPACE_README = """---
title: Redrob Candidate-JD Matching Engine
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Redrob Candidate Discovery — Senior AI Engineer (sandbox)

Paste candidate profiles (JSON Lines, ≤100) → ranked, explained shortlist with
per-candidate recruiter scorecards. Pre-loaded with the released Senior AI
Engineer JD + a 12-candidate sample (strong fits + keyword traps + a honeypot)
so you can click **Rank** immediately.

CPU-only, no network, no LLM calls. The engine reads each candidate's career
*evidence* (not the self-reported skills), parses the JD into requirements +
disqualifiers + location policy, runs a LightGBM/XGBoost learning-to-rank model,
and applies behavioral-availability, location-fit, and **authenticity / fraud**
gates. Validated on an independent 188-candidate gold set: composite 0.907.

The relevance model is specialised for AI/ML/search/ranking roles (this
challenge). Editing the JD shows the JD-understanding + location/seniority gates
adapt; for unrelated roles the ranking still reflects AI/ML fit.
"""

REQUIREMENTS = """gradio>=4.44.0
numpy>=1.26.0
scipy>=1.11.0
scikit-learn>=1.5.0
xgboost>=2.0.0
lightgbm>=4.0.0
"""

DOCKERFILE = """# Self-contained sandbox image (spec 10.5 docker option).
#   docker build -t redrob-sandbox .
#   docker run -p 7860:7860 redrob-sandbox     # then open http://localhost:7860
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
"""


def main():
    # Overwrite in place (no rmtree — avoids Windows directory-handle locks).
    for sub in ('src', 'docs', 'models'):
        (SB / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy('app.py', SB / 'app.py')
    for m in SRC_MODULES:
        if (ROOT / 'src' / m).exists():
            shutil.copy(ROOT / 'src' / m, SB / 'src' / m)
    for mdl in ['ltr_model.json', 'lgb_model.txt']:
        srcp = Path('models') / mdl if (Path('models') / mdl).exists() else Path('artifacts') / mdl
        shutil.copy(srcp, SB / 'models' / mdl)
    shutil.copy('docs/job_description.txt', SB / 'docs' / 'job_description.txt')
    if Path('sample_candidates.json').exists():
        shutil.copy('sample_candidates.json', SB / 'sample_candidates.json')

    (SB / 'README.md').write_text(SPACE_README, encoding='utf-8')
    (SB / 'requirements.txt').write_text(REQUIREMENTS, encoding='utf-8')
    (SB / 'Dockerfile').write_text(DOCKERFILE, encoding='utf-8')

    files = sorted(str(p.relative_to(SB)) for p in SB.rglob('*') if p.is_file())
    total = sum(p.stat().st_size for p in SB.rglob('*') if p.is_file())
    print(f"Built ./sandbox/ ({total/1e6:.1f} MB, {len(files)} files):")
    for f in files:
        print(f"  {f}")
    print("\nDeploy: create a HF Space (SDK=Gradio), upload everything in ./sandbox/.")


if __name__ == '__main__':
    main()
