# Attempt 08 — Technical Deep-Dive: the 0.754 Public Notebook Pipeline

## What this document is

This is a detailed, code-level walkthrough of the pipeline behind `approaches/08_public_notebook_replication/`
— a public Kaggle notebook (`kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20`) that we forked
(unmodified) and ran under our own account to check whether its claimed score was real. It scored
**0.754** balanced accuracy on the official leaderboard, our best submission by a wide margin.

**Important — read this before anything else:** we did not design, train, or tune any part of
this pipeline. It is the work of a long chain of other Kaggle competitors (a dozen+ accounts, 60+
notebook versions). Our own, fully-understood, from-scratch work is attempts 01–07, which top out
at **0.341** (see `docs/HISTORY.md` and `approaches/README.md`). This document exists so the team
can *learn from* the public pipeline's ideas and potentially build our own improved version —
not so we can present it as our own work. See `docs/VIVA_PREP.md` for how this is honestly framed
for the report/viva.

## The competition task, as a reminder

Given a text, decide which of 18 named LLMs wrote it (a style-attribution / authorship problem,
not AI-vs-human detection). Each of ~150 prompts was answered by all 18 models exactly once, which
turns out to be an important structural fact the pipeline exploits (see the DP section below).

---

## Big picture

This is not one model — it's **6 sequential correction stages**, each producing an 18-way
probability adjustment on top of the previous stage's result. Every stage is *gated*: it only
changes a prediction if it is confident enough and agrees enough with the current blend; if a
stage errors or disagrees too much with everything else, it is discarded and the previous result
is kept untouched. This "untrusted worker, verify before merging, fail closed" pattern is itself
a reusable piece of engineering, independent of the ML content.

The central idea repeated across almost every stage: **run the actual candidate LLMs forward over
the text and measure how likely each one finds it** — i.e. treat each of the 18 models as a
language model you can literally run forward on the text (a "perplexity fingerprint"), rather than
only training a generic text classifier.

---

## Stage 1 — Base ensemble (`infer.py`)

1. **Recover prompt groups in the test set.** `test.csv` has no `prompt_id` column (unlike
   `train.csv`), so the pipeline infers which rows answer the same hidden prompt via TF-IDF cosine
   similarity, clustered with a size cap of 18 (a model answers a given prompt at most once).
   Optionally upgraded with dense embedding similarity instead of plain TF-IDF.
2. **Run several independent classifier "members"**, each producing its own 18-way prediction:
   - Frozen pretrained LLM backbones (Qwen3-8B/14B, Qwen2.5-14B, Llama-3.1-8B) + LoRA adapters:
     pool hidden states from 8 fixed internal layers, feed through a linear head. Each has a
     **"plain" version and a "centered" version** — the centered version subtracts the per-prompt-
     group mean from the pooled features before classifying, which cancels out *topic* signal and
     leaves mostly *style* signal. This is a genuinely reusable trick for any style-vs-content
     classification problem where you can estimate which items share content.
   - The large 27B-parameter model itself, quantized to 3–4 bits to fit on the available GPU,
     using the same pool-and-classify idea.
   - A Qwen3-Embedding-8B model with 5 separately-trained LoRA folds, averaged.
3. **Safety gates.** Each expensive/optional member is only blended in if its predictions agree
   enough with the ensemble built so far — otherwise it is silently dropped, so a broken or weak
   member can't actively hurt the final result.
4. **Blend.** Average the members' log-probabilities (mathematically equivalent to a geometric
   mean of their probabilities, renormalized) — a standard "log-opinion pool" ensemble.
5. **Prior correction.** Nudge the final predicted class distribution toward the known training
   class balance using Sinkhorn/iterative-proportional-fitting rebalancing — a standard technique
   for when you suspect the test set's label distribution doesn't exactly match train's.

## Stage 2 — GLM-5.3 vs GLM-5.3-Flash duel (`v1_stage.py` and related files)

For the single hardest pair to distinguish (two sibling GLM models), the pipeline actually runs
**both full models** over each candidate text and records real per-token log-probabilities. This
is expensive, so only the most ambiguous ~40% of rows get it. From the token-level log-probs it
computes:
- Standard summary stats (mean/variance of log-prob, entropy)
- **Fast-DetectGPT's curvature statistic** — a published, known zero-shot AI-text-detection
  formula, reused here as a feature rather than invented fresh
- **Paired features**: the literal difference in log-probability between the two models, token by
  token, turned into a t-statistic — a matched-pairs statistical test used as an ML feature

These ~115 features feed a small logistic regression plus gradient-boosted-tree ensemble, trained
live at inference time on precomputed training features (so the live run doesn't need to re-derive
features for the whole training set from scratch every time).

## Stage 3 — Cheap stylometric nudge (`pngy_residual.py`)

A fast, non-LLM fallback signal: punctuation/function-word/sentence-shape statistics (similar in
spirit to our own attempt 01's stylometric features) feed a small logistic regression trained
separately per model-family. It only gets applied when the current top-2 guesses are nearly tied,
as a lightweight tiebreaker.

## Stage 4 — Kimi-K3 probe (`kimi_plan.py` and related files)

Same "run the real model and look at its likelihood" idea as Stage 2, but for Kimi-K3. To control
cost, most rows only get a **cheap partial pass** (the hidden state from a single middle layer)
through a small pretrained probe; only a small, carefully selected subset of rows gets the full
expensive forward pass. This stage also uses hardcoded rules like "this punctuation style rules
out certain models" (e.g. em-dash usage), mined empirically from the training data — this part is
just competition-specific pattern-matching, not a technique worth generalizing.

## Stage 5 — ATLAS pairwise duel (`atlas_duel.py` and related files)

A different architecture: a smaller model (Qwen3-4B) trained with **18 different learned
"prefixes"** (one per class) and routed LoRA adapters, letting it score the same text under two
different candidate-model "personas" within a single batched forward pass. The raw likelihood
difference between personas is converted into a calibrated score using statistics fit per
class-pair from training data — essentially a small discriminant-analysis calibration for each
pair of classes.

## Stage 6 — GPT sibling reader (`clm_member.py`)

A narrower version of the same duel idea, specifically for telling apart the gpt-5.6 variants
(luna/sol/terra): reads each text under 4 different fixed prompts and compares the resulting
log-probabilities.

---

## The most reusable piece — exact assignment math (`prompt_dp.py` + `gauss.py`)

This is the part most worth studying in depth if the team wants to build an improved pipeline of
our own, because it's genuinely general-purpose, not tied to this competition's specific models.

**The problem:** given a group of N texts known to have N *distinct* authors (since each prompt was
answered exactly once per model — no repeats within a group), and each text's per-class score,
find the best way to assign authors to texts so that no author is used twice.

**What it does:** rather than a heuristic like our own attempt 02's Hungarian-algorithm assignment,
this computes the **exact** posterior probability for every possible assignment using a dynamic
program over subsets of classes (same algorithmic family as the Held–Karp TSP dynamic program),
summing over all possible valid permutations without enumerating them one by one.

On top of that exact assignment, `gauss.py` adds a statistical model for a shared "prompt effect"
— the idea that a single prompt might push every model's response toward certain shared language —
and integrates that effect out mathematically *before* solving the assignment, using an approach
mathematically similar to Linear Discriminant Analysis (whitening by a within-group covariance,
then looking at between-group variance in the whitened space).

---

## What's worth learning from vs. what's just plumbing

**Worth studying and potentially reusing in our own from-scratch pipeline:**
1. Scoring real candidate LLMs' likelihood of the text, instead of only training a classifier on
   hand-made features.
2. The Fast-DetectGPT curvature statistic as an additional feature.
3. Turning raw likelihood differences into calibrated per-class-pair statistics (a per-pair
   discriminant/threshold fit from training data).
4. Group-mean-centering to cancel out topic/prompt content and isolate pure style signal.
5. The exact-assignment DP + Gaussian latent-effect math — the most elegant, genuinely general
   technique in the whole pipeline, and a direct upgrade over our own Hungarian-algorithm approach.
6. Sinkhorn prior correction for label-shift between train and test class distributions.
7. The "gate every optional component by agreement with the rest, fail closed on error" pattern
   for building ensembles out of many independently fallible pieces.

**Not worth replicating — pure plumbing specific to this competition:**
- The hand-reverse-engineered low-bit quantization formats and custom GPU kernels (needed only
  because of Kaggle's GPU/VRAM/runtime constraints).
- The typography-veto rules (em-dash/curly-quote heuristics mined from this exact training set).
- Most of the specific tuning constants scattered through the code — these were trial-and-error
  tuned for this one train/test split, not principled values.

**If the goal is to meaningfully improve our own pipeline (attempts 01–07) without copying this
huge system wholesale, the highest-value next steps are #1, #3, #4, and #5 above** — they are
genuine, general techniques that would transfer to a fresh, smaller-scale pipeline with whatever
pretrained models and compute budget we actually have access to.
