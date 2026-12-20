# "Name That LLM" — Three Options for Closing the Gap to Bronze

Context for anyone reading this: this is for the Kaggle competition **Name That LLM**
(18-class classification — identify which of 18 LLMs generated a given text passage,
scored by balanced accuracy). It's also a graded course assignment: submission requires a
**report** (approach, experiment table, findings, error analysis) and an **oral viva**
defending it. Bronze medal cutoff on the public leaderboard is roughly **0.747** balanced
accuracy.

Our own from-scratch pipeline (TF-IDF + stylometric features + logistic regression, plus a
prompt-grouping post-processing layer we validated and then found doesn't reliably transfer)
currently sits at **0.341** on the real leaderboard — a long way from bronze.

We looked at the top public notebooks for this competition, which score **0.752–0.754**, to
see what's possible and whether any of it is usable. Here's what we found, and three ways we
could go from here.

---

## What the top public notebooks actually are

They are **not** a single person's clean notebook. They're a long fork chain across a dozen+
Kaggle accounts (`kozykappa`, `paysis`, `lightningv08`, `banany338`, `nischaydnk`, and others),
each tweaking one number and re-publishing, over 60+ versions. The current best (0.754) stacks:

1. A **27-billion-parameter quantized LLM (Qwen3.8-27B, NF4), fine-tuned with LoRA adapters**,
   used as the main classifier ("reader"), combined with 6 other smaller reader models.
2. **~35–41 external Kaggle datasets** of other people's *precomputed* outputs — pre-trained
   adapter weights, cached model logits — nothing in the final notebook is computed from raw
   text; the heavy lifting happened in other notebooks we don't have access to or visibility into.
3. **Live calls to other LLMs as judges** (GLM-5.3, Kimi-K3) to pairwise-compare close calls.
4. An **exact combinatorial algorithm** (bitmask dynamic program) that jointly resolves which
   of the 18 models wrote each text in a group of texts that share a hidden prompt (since every
   prompt gets exactly one response per model) — a more rigorous version of an idea we'd already
   tried ourselves (Hungarian-algorithm assignment).
5. A **Gaussian/whitened-PCA discriminant calibration layer**, plus hand-tuned ensemble weights
   (e.g. `GLM_ALPHA`, `CLM_W`) arrived at by trial and error across dozens of submitted versions.

**Interesting finding:** even the notebook authors' own "stripped down, no 27B reader" version
only scores **0.729–0.738**. The jump to 0.754 comes specifically from the giant fine-tuned LLM
reader — the post-processing tricks (grouping, calibration) only add about +0.01–0.02 on top of
an already-strong base classifier. They don't work magic on a weak one. That matches what we
found ourselves: our own grouping layer only helped when the base classifier had real signal,
and actively hurt when it didn't.

---

## Option A — Build our own version of the core idea (recommended)

Skip the 27B reader and the 35 external datasets. Take the one genuinely transferable idea —
**fine-tune a (much smaller) pretrained transformer classifier ourselves** — e.g. DeBERTa-v3-base,
or a small open LLM (Qwen2.5-1.5B, Phi-3-mini), trained on our own 2,699 labeled rows, attached
to the Kaggle notebook as a Model resource, run on Kaggle's free GPU.

- **Pros:** Fully ours — we implement and understand every piece. Fully defensible in the viva.
  Realistic to finish given the ~2 days left. Matches what we'd already identified as the
  natural "next step with more compute" before even looking at public notebooks.
- **Cons:** Won't reach 0.754 — realistically aiming for a meaningful jump over 0.341 (how much,
  TBD — needs an actual experiment), not necessarily all the way to bronze.
- **Report framing:** "inspired by observing that top public notebooks all rely on a fine-tuned
  transformer backbone; we built our own smaller-scale version and understood the full pipeline."

## Option B — Adapt select pieces, implemented ourselves

Same transformer classifier as Option A, **plus** re-implement (ourselves, from the algorithm
description, not copy-pasted) one or two specific techniques we can fully explain:
the exact combinatorial posterior for prompt-groups, and/or calibrated soft ensembling —
but validated carefully against a real submission before trusting it, given what we learned
from our own grouping layer backfiring earlier.

- **Pros:** Potentially closes more of the gap than Option A alone, while everything in the
  pipeline is still something we wrote and can defend.
- **Cons:** More implementation time and risk; the exact-posterior DP is non-trivial to get
  right; still depends entirely on Option A's classifier being strong enough for the
  post-processing to help rather than hurt (per the finding above).

## Option C — Try to copy the public pipeline as closely as possible

Attempt to directly reproduce the 0.752–0.754 chain for the leaderboard score.

- **Pros:** Highest possible leaderboard score, if it can be made to run at all.
- **Cons / real risks:**
  - **Can't fully reproduce it** — it depends on other people's precomputed datasets we don't
    own or understand; re-training an equivalent 27B LoRA adapter ourselves is a multi-day GPU
    job we don't have time for, and risks exceeding Kaggle's code-competition rerun time limit.
  - **Can't defend it in the viva** — nobody in the original fork chain, including its own
    authors, can explain *why* a specific knob was tuned to its value beyond "it scored 0.001
    higher." That kind of trial-and-error tuning doesn't survive "explain this" questioning.
  - **Integrity risk** — submitting a near-verbatim copy of other competitors' public kernels as
    original graded coursework, when the assignment explicitly requires a report on *your*
    approach and a defense of *your* work, may be treated as a violation independent of how well
    it scores — this is a question for whoever is accountable for the course's integrity policy,
    not a purely technical judgment call.
  - **Submission risk** — only 2 of 5 daily submissions remain today; spending them on a pipeline
    we don't understand, that may not even finish within Kaggle's time limit, is a real gamble.

---

### Our recommendation

Option A, with Option B's techniques layered in only if time and validation allow. Option C is
not something we'd recommend attempting for a graded assignment with an oral defense component.
