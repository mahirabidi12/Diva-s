# Google Form answers (copy-paste)

## Project title
Whodunit: Catching Which LLM Really Wrote Your Synthetic Data

## Your idea in one sentence
For ML teams who build or buy LLM-generated training data and can't verify which model actually produced it, we will fine-tune DeBERTa-v3 (plus a LoRA-tuned Qwen2.5-1.5B) on the Name That LLM corpus of 18 frontier models so that it identifies the likely source model of each passage and estimates the model mix of a whole dataset, and show it beats a prompted Qwen2.5-7B baseline on balanced accuracy.

## 1. What?
A lot of training data is now written by other LLMs, and a dataset card saying "generated with GPT-5.5" can't be checked. That matters for three reasons:
- Several providers forbid using their outputs to train competing models. Anthropic reported distillation of Claude at scale in 2026: about 190M exchanges across seven labs.
- A secretly mixed dataset hurts reproducibility.
- Watermarks only work when the provider cooperates.

The people who have this problem are dataset curators, ML engineers using synthetic data, and AI governance/audit teams. Our product is a small web app: upload a dataset, pick the claimed source model, and get the estimated share of each model and provider, a warning if it doesn't match the claim, and the passages that look most suspicious, with evidence.

## 2. Data
Name That LLM, Kaggle (https://www.kaggle.com/competitions/name-that-llm), CC BY-SA 4.0:
- 2,699 labelled passages (36–274 words) written for 150 prompts by 18 models from OpenAI, Google, Anthropic, ZAI, Qwen and Moonshot. Each prompt is answered once by every model.
- A hidden test set of ~4,000 passages on unseen prompts, scored on Kaggle, which gives us an evaluation no one on the team can tune on.
- Already downloaded through the Kaggle API, and our first baseline has been run on it.

Extra data: Sun et al. 2025 "Idiosyncrasies in LLMs" (MIT licence, https://github.com/locuslab/llm-idiosyncrasies), with about 11k responses each from ChatGPT, Claude, Grok, Gemini and DeepSeek. We'll use it for provider-level training and as a test set from a different domain.

## 3. Model
- **Main model:** DeBERTa-v3-base (184M), fully fine-tuned for 18-way classification. Passages are short, so a run takes under 30 minutes on a free Kaggle/Colab T4.
- **Stretch model:** Qwen2.5-1.5B with a LoRA classification head, in 4-bit, which also fits a T4.
- **Combined with our own features:** character/word n-grams, hand-built style features, and per-prompt "centering" that removes the topic signal.
- **Two steps specific to this data:** (1) recover which test passages answer the same prompt; (2) assign at most one passage per model within each group.
- **Dataset level:** an EM prior adjustment turns per-passage probabilities into each model's share of an uploaded dataset.
- **Unknown models:** a "none of the 18" option.
- **Kaggle limits:** the final notebook runs offline in ≤ 9 hours.

## 4. Baseline
- **Prompted baseline:** Qwen2.5-7B-Instruct on a free Kaggle GPU. It gets the 18 model names and two example passages per model, and is asked which model wrote a held-out passage. Scored on the same prompt-grouped folds as our model.
- **Classical baseline (already run):** TF-IDF on character 1–5-grams and word 1–2-grams, then logistic regression: 0.32 balanced accuracy (chance is 0.056), 0.67 at provider level.

## 5. Metric
**Main metric:** balanced accuracy (the competition metric), measured with 5-fold validation where each prompt's passages stay in the same fold, plus the Kaggle private leaderboard.

| Metric | Now | Target |
|---|---|---|
| 18-model balanced accuracy | 0.32 | ≥ 0.60 |
| Provider-level accuracy | 0.67 | ≥ 0.90 |
| Margin over the prompted baseline | – | clear, with bootstrap confidence intervals |
| Smallest contamination share detected in a 500-passage "single-model" dataset | ~15% | ≤ 5% |
| Error in the 18-model mix estimate (total variation) | – | ≤ 0.10 |
| Kaggle private leaderboard | – | top 10% |

**User test:** 6–8 users try to find a secretly mixed dataset with and without the tool. We record accuracy and time taken.

## 6. Plan
**Roles**
- **Mahir Abidi:** data and features (validation split that keeps prompts together, style features, prompt centering, ablations)
- **Sanaa Ara:** fine-tuning (DeBERTa-v3, Qwen LoRA, combining models, offline Kaggle notebook)
- **Chhavi:** test-time structure and auditing (prompt-group recovery, model assignment, "none of the 18" option, EM mix estimate)
- **Aanvi Solanki:** product (prompted baseline, web app, user tests, pitch deck)

**Week by week**
- **W1:** validation split, first Kaggle submission, prompted baseline, contamination simulator
- **W2:** style features; DeBERTa fine-tune; mix estimate; app skeleton
- **W3:** Qwen LoRA; prompt-group recovery; app charts
- **W4 (milestone):** combined model vs both baselines; model assignment within groups; model wired into the app
- **W5:** test on Sun et al. data; "none of the 18" option; first user round
- **W6:** final Kaggle notebook; final numbers; second user round
- **W7:** demo day
- **W8:** report and pitch deck

Everyone walks the others through their part every week.

**Plan B**
- If 18-way accuracy stalls below about 0.45, we turn it into a provider-level (6-class) auditor. The baseline is already 0.67 there.
- If the LoRA model doesn't fit Kaggle's limits, we ship DeBERTa plus the classical model.
- If we can't find outside users, we test with classmates and TAs.

## Link to your 1–2 page proposal
(paste the Google Doc / Drive PDF link here; set sharing to "Anyone with the link can view")

## Quick baseline result (optional)
TF-IDF (char 1–5 + word 1–2 grams) + logistic regression: 0.32 balanced accuracy on all 2,699 training passages (5-fold CV, each prompt's passages kept in one fold; chance = 0.056); 0.67 provider-level accuracy. The prompted Qwen-7B baseline will be run in week 1.
