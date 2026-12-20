# 01 — EDA + baseline

## Goal
Understand the data (per-model style tics, length/punctuation distributions) and establish a
simple, explainable baseline: TF-IDF (word + character n-grams) → Logistic Regression / Linear
SVM, validated with GroupKFold on `prompt_id`.

## Plan
1. EDA: text length, punctuation/em-dash/sentence-length distributions per model; most
   distinctive words/n-grams per class (e.g. via chi-square or mutual information against TF-IDF).
2. Baseline 1: word TF-IDF + multinomial Logistic Regression.
3. Baseline 2: character n-gram TF-IDF + Linear SVM.
4. Compare CV (GroupKFold, balanced accuracy) between the two; pick best, submit.
5. Confusion matrix + per-class recall → error analysis, feed into `docs/HISTORY.md` and
   `docs/VIVA_PREP.md`.

## Status
Done (v2). Run on Kaggle via `kaggle kernels push` — see `output/` for the downloaded log and
submission. Results and next steps logged in `docs/HISTORY.md`.

## Results
- v1 (ensemble, standard-scaled stylo features, vocab fit before CV split): 0.3071 CV.
- v2 (single LogisticRegression, L2-normalized stylo block, features fit fresh per fold):
  **0.3289 ± 0.0115** CV balanced accuracy.
- Error analysis: near-all confusion is within-family sibling pairs (gemini-3.6/7/8-flash;
  gpt-5.6-luna/sol/terra; glm-5.3 vs glm-5.3-flash; claude-sonnet-5 vs claude-opus-4-6).
  Non-sibling models score much higher individually (gemini-3.1-pro-preview 0.70 recall,
  gpt-6-astra 0.59). Full detail in `docs/HISTORY.md` and `docs/VIVA_PREP.md`.
- Not yet submitted to the competition leaderboard — this is a code competition
  (`test.csv` is a 3-row public stub), need the official "Submit to Competition" flow, not a
  raw `kaggle competitions submit` of this stub output.
