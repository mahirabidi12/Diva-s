# Handoff prompt: paste everything below into Claude (for Chhavi and anyone else joining)

---

You're joining a 4-person student team (Sanaa Ara, Mahir Abidi, Chhavi, Aanvi Solanki) working on the Kaggle competition **"Name That LLM"** (https://www.kaggle.com/competitions/name-that-llm). It's also our NLP & Transformers course capstone. You have no prior context, so read all of this before doing anything. **Time is very short and submissions are scarce. Don't experiment blindly.**

## 1. The competition, in brief
- **Task:** given one passage of 40–250 words, predict which of **18 LLMs** wrote it. 18-way classification.
  - OpenAI: gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra
  - Google: gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash
  - Anthropic: claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5
  - Qwen: qwen3.8-max · ZAI: glm-5.3, glm-5.3-flash · Moonshot: kimi-k3
- **Metric:** balanced accuracy (mean per-class recall).
- **Data:** `train.csv` has 2,699 passages for 150 prompts (`id, prompt_id, text, model`). Each model answers each prompt once. The hidden test set is about 4,000 passages on **unseen prompts**, with **no prompt_id**, and the per-model counts are **uneven**.
- **Code competition:**
  - Your notebook must read `/kaggle/input/competitions/name-that-llm/test.csv` and write `submission.parquet` (`id, model`).
  - At most 9 h runtime, **internet off**.
  - Public pretrained models/datasets attached as inputs are allowed.
  - During a normal save, test.csv has only 3 rows. The real scoring happens on a hidden rerun after you click **Submit**, and that rerun takes about 4–8 h for the big pipelines.
- **Limits and dates:**
  - **5 submissions/day per team.** We realistically have **5–10 submissions left in total** for this push.
  - Team merge/entry deadline: **6 Jan 2027**. Final submission deadline: **13 Jan 2027**. Pick 2 final submissions.
- **Rules that matter:**
  - No private code sharing outside our team.
  - Public notebooks may be forked, but **always credit the authors** in the submission description and the report. Our course treats uncredited copying as plagiarism (an F grade).

## 2. Where we stand (public leaderboard, 22 Dec 2026)
- **Our best: 0.755** (silver zone). Medal cutoffs as of 21 Dec, with about 10.7k teams:
  - **Gold** ≈ top 31 → needs **≈0.797**
  - **Silver** = top 535 → **0.755** (we're right on the edge, with 143 teams tied at 0.755)
  - **Bronze** = top 1,071 → 0.754
- **The public frontier is 0.756–0.758.** Gold (0.797) is about +0.04 beyond *all* public work, so it needs genuinely new signal, not a fork. The realistic goal: **move clearly up within silver with direct, justified improvements on the best public pipeline**, while staying alert to any real breakthrough.

## 3. Everything we've submitted (team Kaggle submissions)
| # | Who | What | Public LB |
|---|---|---|---|
| 01 | Mahir (from scratch) | word+char TF-IDF + 58 stylometric features + logistic regression, GroupKFold CV 0.329 | **0.341** |
| 05 | Mahir (from scratch) | + MiniLM sentence embeddings + prompt-group clustering (forced to n/18 clusters) + Hungarian assignment, CV 0.428 | 0.317 |
| 06 | Mahir (from scratch) | same as 05 with grouping turned off, CV 0.339 | 0.327 |
| 08 | Mahir (fork, credited) | kozykappa's public "[LB 0.754] Qwen3.8-27B NF4 weight 2.20" notebook, unmodified | **0.754** |
| 09 | Sanaa (fork, credited) | kozykappa's public "[LB 0.755] Kimi Probe Calibration + Qwen 27B" (Kimi probe weight 0.10 → 0.08, plus per-stage time-limit guards) | **0.755** |

Attempts that were never submitted (Mahir's repo): 02 grouping+assignment (CV 0.414), 03 hierarchical family→sibling (CV 0.410, worse), 04 regularisation sweep (CV ceiling about 0.414), 07 fine-tuned DeBERTa-v3-base (CV 0.295, underperformed).

Mahir's repo, with all notebooks, logs and docs (HISTORY.md, ATTEMPT_08_TECHNICAL_DEEPDIVE.md, VIVA_PREP.md): **https://github.com/mahirabidi12/Diva-s**

## 4. What we learned from scratch (Sanaa's local experiments; keep these findings)
- **Prompt groups can be recovered** in test by clustering on content-word TF-IDF: average linkage, cosine distance threshold 0.90. ARI 0.96 vs the true prompt_id.
- **Why Mahir's grouping dropped on the leaderboard:** it forced the number of clusters to n/18. The hidden test has *partial* prompt groups (2–18 models), so different prompts got merged and the one-model-per-prompt constraint was applied wrongly.
  - In simulation with partial groups: forced n/18 gave 0.355–0.380, threshold clustering gave 0.377–0.409.
  - The top public notebooks also cap groups at 18 and don't force labels to be distinct, which agrees with this.
- **Our own frozen-LLM reader:** frozen Qwen3-0.6B/1.7B base → mean-pooled hidden states from 7 layers → per-prompt centering (subtract the group mean to remove topic) → logistic regression → threshold grouping → at-most-one assignment.
  - CV 0.621 with full groups, 0.563 with partial groups (TF-IDF: 0.45).
  - End-to-end fake test: 0.56–0.60.
  - Code: `kaggle/v2/whodunit_v2.py` (on Sanaa's machine). This is our "own model" for the course, **not** the leaderboard push.

## 5. The public pipeline we build on (understand this first)
Every public notebook at 0.75+ is the same ~10.5k-line pipeline, tweaked by many people:
- **Readers:** LoRA-adapted LLMs (Qwen3-14B/8B, Llama-3.1-8B, Qwen2.5-14B), DeBERTa, a **Qwen3.8-27B NF4 reader (weight 2.2)**, and a Qwen3-Embedding-8B member. Each gives 18-way scores; "centered" variants subtract the prompt-group mean.
- **Prompt grouping:** TF-IDF / Qwen-embedding clustering, capped at 18, with joint attribution over groups.
- **Second-look stages:** GLM-5.3 likelihood, Kimi-K3 probe, a class-tagged GPT reader, and **ATLAS** pairwise duels (within family, then cross-family).
- **Inputs:** about 19 datasets + 20 models + 1 notebook output, two T4 GPUs, internet off. Don't remove inputs.
- **Lineage of the gains:**

| Change | Public LB |
|---|---|
| Paysis 27B NF4 reader, weight 2.0 | 0.752 |
| kozykappa: weight 2.2 | 0.754 |
| wellkilo: cross-family ATLAS | 0.755 |
| kozykappa: Kimi probe 0.08 + time guards | 0.755 |
| lightningv08: challenger weight 0.20/0.30, shared ATLAS read | 0.756 |
| + evereschen **Flash Morphology Gate** (Gemini 3.7 vs 3.8 flash fix using same-prompt pairs) | 0.757 |
| kozykappa: dual prompt matching + peer consistency (Claude/Gemini duplicate fixes, at most 8 corrections) | 0.757 |

## 6. Current best public candidates (fork these; don't rebuild them)
1. `matterhorn3838/name-that-llm-v1`: **top of the public score ranking.** It's the 0.756 lightningv08 line + Flash Morphology Gate with `WEIGHT = 0.30` (identical to `pedrowesterhout/ntl-0757-flashgate` except that one line).
2. `kozykappa/lb-0-757-ntl-probe-calibration-family-atlas`: **0.757**, a *different branch* (dual prompt matching + peer-consistency corrections for Claude/Gemini).
3. `mizeroluckygall/name-that-llm-flash-morphology-gate-on-0-756`: same as #1, with clear documentation.

## 7. THE AGENDA (in this order; every submission must have a written reason)
**Step A: secure silver (1 submission).**
Fork #1 (matterhorn V1). Copy & Edit → Save Version (Save & Run All) → wait for the 3-row run to complete → Submit `submission.parquet`. Description: "Reproduction of matterhorn3838 / lightningv08 0.756 line + evereschen Flash Morphology Gate (credited)".

**Step B: our first real improvement, merging the two branches (1–2 submissions).**
The Flash gate (Gemini 3.7/3.8 only) and kozykappa's dual-prompt-matching peer consistency (Claude/Gemini duplicate assignments) touch *different* errors. So:
1. Take notebook #1 as the base.
2. Port kozykappa-0.757's "Dual Prompt Matching & Peer Consistency" cells to run **after** the Flash gate.
3. Respect its safeguards: both matchers must agree, Claude/Gemini families only, at most one correction per group, at most 8 corrections total.
4. Make sure it doesn't undo Flash-gate moves.

Our justification: two independent corrections should add up. Test it locally on the 3-row preview, then submit.

**Step C: principled tuning only (1–3 submissions).**
Each change must be motivated by a finding, not a random weight sweep. Candidate levers:
- Prompt-group cap and threshold, informed by our partial-group finding.
- Restricting the ATLAS cross-family duel to the most-confused sibling pairs (Gemini Flash 3.6/3.7/3.8; GPT-5.6 sol/luna/terra; glm-5.3 vs claude-opus-5).
- Adding our own Qwen reader (from section 4) as a *gated* extra member. Only include it if it agrees with the blend often enough, as the pipeline already does for other members.

Log every submission: notebook, change, reason, score.

**Step D: final selection.**
Choose 2 final submissions: the best public-LB one, and the most principled one (less likely to be overfit to the public leaderboard).

## 8. How to work
- Never spend a submission on a change you can't explain in one sentence.
- Before submitting, make sure the Save & Run All version finished successfully and `submission.parquet` exists in its Output.
- Big pipelines take about 4–8 h to score, so start runs early. Several can run in parallel across our accounts. Pushing and running a notebook doesn't use a submission; only clicking Submit does.
- **Credit every author** in each submission description and in `docs/HISTORY.md` of Mahir's repo.
- Report back with: what you changed, why, the run status, and the score.
