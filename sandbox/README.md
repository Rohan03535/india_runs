---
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
