---
title: "Whodunit: Catching Which LLM Really Wrote Your Synthetic Data"
subtitle: "Every dataset has a suspect. · NLP and Transformers Capstone Proposal · Product Track"
author: "Mahir Abidi · Sanaa Ara · Chhavi · Aanvi Solanki"
---

**Idea in one sentence.** For ML teams who build or buy LLM-generated training data and can't verify which model actually produced it, we will fine-tune DeBERTa-v3 (plus a LoRA-tuned Qwen2.5-1.5B) on passages from 18 frontier LLMs. The model will identify the likely source of each passage and estimate the model mix of a whole dataset, and we will show it beats a prompted Qwen2.5-7B baseline on balanced accuracy.

## 1. What is the problem, and who has it?

More and more training data is written by other LLMs. A dataset card that says "generated with GPT-5.5" is taken on trust.

- **Licensing.** Several providers forbid using their outputs to train competing models. In 2026 Anthropic reported distillation of Claude at industrial scale, about 190M exchanges across seven labs.
- **Reproducibility.** A "single-model" dataset that is secretly mixed makes results harder to explain.
- **Watermarks don't cover it.** SynthID-style watermarks only help when the provider cooperates, and they weaken after paraphrasing.

The people with this problem are dataset curators, engineers using synthetic data, and the governance teams who approve it. They don't need a verdict on one paragraph. They need to know something like *"about 15% of this dataset doesn't look like the model it claims."* Liang et al. (ICML 2024) used the same corpus-level idea to estimate that around 10.6% of ICLR 2024 review sentences were substantially LLM-modified.

**Whodunit** is a small web app. You upload a CSV or JSONL file of texts and pick the claimed source model. It shows the estimated share of each model and provider with confidence intervals, a warning if the data doesn't match the claim, and the most suspicious passages along with the cues behind each call.

## 2. Data (already in hand)

- **Name That LLM** (Kaggle, CC BY-SA 4.0):
  - 2,699 labelled passages (36–274 words, median 101) written for 150 prompts by 18 models from OpenAI (5), Google (4), Anthropic (5), ZAI (2), Qwen (1) and Moonshot (1). Each prompt is answered once by every model.
  - A hidden test set of ~4,000 passages on unseen prompts, scored by Kaggle, which gives us an honest evaluation that no one on the team can tune on.
- **Sun et al. 2025** (MIT licence): about 11k responses per model from ChatGPT, Claude, Grok, Gemini and DeepSeek. We use it for provider-level training and as a test set from a different domain.

We downloaded the Kaggle data this week. Two early findings:

- **Punctuation alone separates most providers.** Claude and GLM use em dashes in 63–83% of passages and never use curly apostrophes. Gemini almost never uses em dashes. Only the GPT family uses curly quotes.
- **A random train/validation split scored lower than a prompt-grouped one** (0.10 vs 0.32). When the other 17 answers to the same prompt sit in training, topic words drag predictions toward the wrong model. So we keep prompts together in every evaluation.

The Kaggle data can't be redistributed, so our repo stays private until the competition closes (13 Jan 2027).

## 3. Model

- **Main model:** DeBERTa-v3-base (184M), fully fine-tuned for 18-way classification. Passages are short, so a run takes well under an hour on a free T4.
- **Stretch model:** Qwen2.5-1.5B with LoRA and a classification head in 4-bit. It also fits on a T4.
- **Our own features:** we combine both models with character and word n-grams, hand-built style features, and per-prompt centering, which removes the topic signal so mostly the style is left.
- **Two steps that use how the data is built:**
  1. Cluster test passages that answer the same prompt.
  2. Assign at most one passage per model within each group. With the true groups this step alone adds 10 points.
- **Dataset level:** an EM prior adjustment (Saerens et al., 2002) turns per-passage probabilities into each model's share of an uploaded dataset.
- **Unknown models:** a "none of the 18" option, tested by holding one provider out of training.

## 4. Baseline

- **Prompted model:** Qwen2.5-7B-Instruct on a Kaggle GPU. It is given the 18 model names and two example passages per model, then asked which model wrote a held-out passage. It is scored on the same folds as our model.
- **Classical baseline (already run):** TF-IDF on character and word n-grams, then logistic regression. It reaches **0.32 balanced accuracy** (chance is 0.056) and **0.67 at provider level**.

## 5. Metric and targets

The main metric is balanced accuracy, the competition's own metric, measured with prompt-grouped 5-fold validation and on Kaggle's private leaderboard.

| Metric | Now | Target |
|---|---|---|
| Balanced accuracy, 18 models | 0.32 | ≥ 0.60 |
| Provider-level accuracy | 0.67 | ≥ 0.90 |
| Smallest contamination share detected (500-passage dataset) | ~15% | ≤ 5% |
| Error in the 18-model mix estimate (total variation) | – | ≤ 0.10 |
| Margin over the prompted baseline | week 1 | clear, with bootstrap confidence interval |
| Kaggle private leaderboard (~7,200 teams) | – | top 10% |

We already ran the contamination check on the baseline. We built a 500-passage "GPT-5.5" dataset that secretly contained 15% Claude text. The baseline estimated 14.6% ± 5% non-OpenAI text. On a clean dataset it estimated 0.6%.

**User test.** 6–8 people (classmates, TAs, and people who work with datasets) each get three small datasets, one of them secretly mixed. They try to find it with the tool and without it. We record how many get it right and how long it takes.

## 6. Plan

| Week | Mahir Abidi: data and features | Sanaa Ara: fine-tuning and Kaggle | Chhavi: test-time structure and auditing | Aanvi Solanki: product and users |
|---|---|---|---|---|
| 1 | Prompt-grouped validation split; error analysis | First Kaggle submission | Contamination simulator | Prompted Qwen-7B baseline |
| 2 | Style features; prompt centering | DeBERTa-v3 fine-tune | EM mix estimate with confidence intervals | App skeleton |
| 3 | Per-model fingerprint analysis | Qwen-1.5B LoRA; offline model files | Prompt-group recovery in test | Mix charts and warnings |
| 4 (milestone) | Ablations | Combined model vs baselines | Model assignment within groups | Fine-tuned model inside the app |
| 5 | Test on Sun et al. data | Tuning within the 9 h offline limit | "None of the 18" option | User test, round 1 |
| 6 | Error analysis | Final Kaggle notebook | Final contamination numbers | User test, round 2; final app |
| 7–8 | Demo day, then report and pitch deck, with everyone writing their own part | | | |

Each week, every member walks the other three through their part, so all four of us can explain any part of the project.

**Plan B.**

- If 18-way accuracy stalls below about 0.45, Whodunit becomes a provider-level (6-class) auditor. The baseline is already 0.67 there, and the dataset-mix estimate is far more reliable.
- If the LoRA model doesn't fit Kaggle's offline limits, we ship DeBERTa plus the classical model.
- If outside users are hard to find, we test with classmates and TAs and report that.

**Sources.** Name That LLM (Kaggle, 2026) · Sun et al., *Idiosyncrasies in LLMs*, ICML 2025 · Liang et al., *Monitoring AI-Modified Content at Scale*, ICML 2024 · Cai et al., *Auditing Model Substitution in LLM APIs*, NeurIPS 2025 · Saerens et al., Neural Computation 2002 · Anthropic distillation reports (Feb and Sep 2026). AI assistants helped with the literature search and drafting. All experiments and decisions are the team's own.
