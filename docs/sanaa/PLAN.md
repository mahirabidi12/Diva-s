# Whodunit / Name That LLM: Implementation Plan (from 2026-12-15)

## Hard dates
- **2027-01-06:** entry + team-merge deadline. All 4 members must accept the rules and merge into ONE Kaggle team before this date (otherwise sharing code between us breaks the rules).
- **2027-01-13:** final submission deadline. Pick 2 final submissions.
- 5 submissions/day per team. Notebook ≤ 9 h, internet off.

## Where we are (prompt-grouped 5-fold CV on train; LB = public leaderboard)
| Step | CV balanced accuracy |
|---|---|
| char 1–5 + word/punct 1–2 TF-IDF → logistic regression | 0.352 |
| + per-prompt centering (recovered groups) | 0.398 |
| + at-most-one-per-model assignment (recovered groups) | **0.454** |
| same with TRUE prompt groups (upper bound) | 0.461 |
| with 25% of passages randomly dropped (uneven test counts) | 0.426 |

- **Prompt-group recovery works.** Content-word TF-IDF + average-linkage clustering (cosine distance threshold 0.90) gives ARI 0.96 and purity 0.98 against the true prompt ids, as good as knowing them.
- **External "Response Corpus" (24k passages, normalized from markdown) HURTS n-gram models:** fold scores fell, e.g. 0.452 → 0.378 at weight 1, 0.406 at weight 0.3. The data comes from different prompts and formats, and it is very imbalanced (Gemini Flash models <100 each). Don't add it naively; revisit later as pretraining for transformers.
- **Public LB (2026-12-15, 9,661 teams):** #1 0.842, #10 0.813, #100 0.750; ranks 250–3000 sit at 0.72–0.74 (a widely copied public notebook); median 0.656. Top-10% ≈ 0.736.
- Public notebooks use: prompt matching (same idea as ours), fine-tuned transformers (ModernBERT/Qwen-embedding LoRA, about 0.68), large-LLM LoRA (Qwen3.8-27B, about 0.70–0.74), and ensembles. We build our own; we only read theirs when stuck, and credit them.

## Submission roadmap
| Version | What | Owner | Expected |
|---|---|---|---|
| **v1 (ready)** | TF-IDF LR + group recovery + centering + assignment. CPU, ~30 s | Sanaa | CV 0.45; gives our first LB calibration point |
| v2 | Fine-tuned DeBERTa-v3-base / ModernBERT-base, 5-fold prompt-grouped, Kaggle T4 → same post-processing → average with v1 | Sanaa | big jump (main lever) |
| v3 | Style features + "sibling" specialists (Gemini Flash 3.6/3.7/3.8, GPT-5.6 sol/luna/terra) | Mahir | +sibling recall |
| v4 | Better assignment: soft constraints, tune clustering threshold on the bigger test, calibrate per-model priors (EM) | Chhavi | +2–5 pts |
| v5 | Small-LLM LoRA (Qwen 1.5B–8B, 4-bit) and/or external data as a pretraining stage, then fine-tune on competition data | Sanaa + Mahir | push to 0.75+ |
| — | Prompted Qwen-7B baseline (course requirement), app | Aanvi | course deliverable |

## Rules for every experiment
1. Always prompt-grouped CV (GroupKFold on prompt_id). Never random splits.
2. Evaluate after post-processing using *recovered* groups, not true ones.
3. Log every run (version, CV, LB) in `RESULTS.md`; the LB is just one more noisy test, so trust CV.
4. Before each submission, run it locally end to end on a fake test (a held-out fold).
