---
title: Redrob Candidate-JD Matching Engine
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Redrob Candidate–JD Matching Engine (sandbox)

Paste **any** job description + candidate profiles (JSON Lines, ≤100) and get a
ranked, explained shortlist with per-candidate recruiter scorecards.

CPU-only, no network, no LLM calls. The engine reads each candidate's career
*evidence* (not the self-reported skills), parses the JD into requirements +
disqualifiers + location policy, runs a LightGBM/XGBoost learning-to-rank model,
and applies behavioral-availability, location-fit, and **authenticity / fraud**
gates. Validated on an independent 188-candidate gold set: composite 0.907.

Pre-loaded with the released Senior AI Engineer JD and a 12-candidate sample
(strong fits + keyword traps + a honeypot) so you can click **Rank** immediately.
