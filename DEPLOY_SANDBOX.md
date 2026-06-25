# Deploying the sandbox (mandatory Stage-1 link)

The submission requires a hosted sandbox where the ranker runs on a small sample
(≤100 candidates) and produces a ranked CSV, in <5 min CPU (spec §10.5). Our
`./sandbox/` folder is a complete, self-contained Gradio app — lightweight
(~0.7 MB, no torch/embeddings/network), pre-loaded with the JD and a 12-candidate
sample so reviewers can click **Rank** immediately.

First (always): regenerate the folder so it can't drift from the code:
```bash
python make_sandbox.py        # writes ./sandbox/
```

## Option A — HuggingFace Space (recommended, free)

1. Create a Space at https://huggingface.co/new-space → **SDK: Gradio**, hardware: CPU basic (free).
2. Upload **everything inside `./sandbox/`** (the web "Files → Add file → Upload" works, or via git):
   ```bash
   git clone https://huggingface.co/spaces/<you>/redrob-ranker hf_space
   cp -r sandbox/* hf_space/ && cd hf_space
   git add . && git commit -m "Redrob candidate-JD ranker sandbox" && git push
   ```
3. The Space builds in ~2-3 min and serves the demo. Put that URL in
   `submission_metadata.yaml` → `sandbox_link` and the portal.

## Option B — Docker (spec-allowed fallback; also good for Stage-3)

A `Dockerfile` is inside `./sandbox/`:
```bash
cd sandbox
docker build -t redrob-sandbox .
docker run -p 7860:7860 redrob-sandbox      # open http://localhost:7860
```
Push to a public registry and use the `docker pull`/`docker run` recipe as the
sandbox link, or paste this recipe in the GitHub README (spec §10.5 fallback).

## Option C — Google Colab

Upload `sandbox/` to Colab (or `git clone`), then:
```python
!pip install -r sandbox/requirements.txt
%cd sandbox
!python app.py        # Gradio prints a public share URL
```

## What reviewers will see / test
- Paste any JD + candidate JSON Lines (≤100) → ranked shortlist + per-candidate
  recruiter scorecards, with honeypot / location / unsupported-claim flags.
- Pre-loaded: the released Senior AI Engineer JD + a 12-candidate sample (genuine
  fits + keyword traps + a honeypot). Runs in seconds on CPU.

The sandbox uses the **same** pure-LTR × gates pipeline as `rank.py`; it only
recomputes features live for the uploaded sample instead of loading the full
precomputed matrix.
