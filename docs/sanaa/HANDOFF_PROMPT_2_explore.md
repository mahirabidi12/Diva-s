# Prompt 2 for Chhavi's Claude (paste everything below)

---

You're continuing our team's work on Kaggle **"Name That LLM"** (background is in the first handoff prompt). Your job now: **find and prepare new improvements that the team hasn't tried**, validate them offline, and submit only the ones that clearly help.

## Where we are
- Team best public LB: **0.755**. Gold ≈ 0.797. Public notebooks top out at 0.756–0.757.
- **Submissions today: you have 2.** The team limit is 5/day: 2 are already used and Sanaa takes 1. The limit resets at 05:30 IST (00:00 UTC). Submit very carefully. Never spend a submission on an idea that hasn't been researched and validated offline first.

## Already done or in progress: don't repeat these
1. **Attempt 10:** unmodified fork of `matterhorn3838/name-that-llm-v1` (lightningv08 0.756 + evereschen Flash Morphology Gate). The control.
2. **Attempt 11:** Attempt 10 + kozykappa-0.757 dual prompt matching / peer consistency.
3. **Sanaa's "Whodunit v3":**
   - What it is: frozen Qwen3-0.6B + 1.7B base models; mean-pooled hidden states (7 layers); centred within prompt groups (recovered by TF-IDF clustering, cosine distance 0.90); logistic-regression head trained on train.csv.
   - How it's added: blended into `infer.py` after the native stage as `log P + 0.2·log Q`, with an agreement gate.
   - Bigger readers and feeding this reader into later stages are also Sanaa's.
4. Excluded: forking other public 0.754–0.757 variants or tweaking their weights (±0.001, overfits the public LB), and from-scratch TF-IDF/DeBERTa models (ceiling 0.34).

## Validate offline first (mandatory)
Use the public dataset **`tbn12321/ntl-stack-oof`**:
- It holds 5-fold out-of-fold log-probs on train from a stack that scores 0.758 on the LB.
- `folds` are grouped by prompt_id, and `ids` are aligned to train.csv.

An idea qualifies only if:
- it improves balanced accuracy on these folds, with any weight or threshold chosen inside the training folds only, **and**
- it still helps when you simulate partial prompt groups (keep a random 2–18 models per prompt), since the hidden test has uneven model counts.

## Directions to research (new to the team)
- **Specialist "gates" for other confusable groups,** built the way the Flash gate is (same-prompt pairs, trained only on external data):
  - GPT-5.6 sol/luna/terra
  - the Claude opus/sonnet/fable variants
  - glm-5.3 vs glm-5.3-flash
- **Per-class log-prob offsets** tuned for balanced accuracy.
- **Better recovery of test prompt groups.** Wrong merges hurt badly.
- **Test-time self-training** on confident test rows.
- **A gated reader trained on external labelled data:** `olegzholobov/name-that-llm-response-corpus`, `crtproduction/name-that-llm-open-pool`. Normalize the markdown and balance the classes.
- Anything else you find that is genuinely new (not a weight tweak).

Build each notebook on Attempt 10's base, with the change clearly marked and fail-safe (if your stage fails, the base output is kept). Credit every public author in the description.

## GitHub (required)
- Repo: https://github.com/mahirabidi12/Diva-s
- Create a branch named **`chhavi`** and push **all** your work there. **Never push to `main`.**
- For each approach, add a folder under `approaches/` with:
  - the notebook
  - `kernel-metadata.json`
  - the offline-validation script and its results
  - the Kaggle score once known
- Append an honest entry (including what failed) to `docs/HISTORY.md` on your branch.
- Commit clearly and check `git status` and the diff before every push.

## Report back
For each approach: what it changes, the offline result, whether you submitted it and why, the LB score, and the branch/commit.
