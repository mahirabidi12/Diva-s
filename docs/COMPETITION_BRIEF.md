# Competition Brief — Name That LLM

Source: https://www.kaggle.com/competitions/name-that-llm (the overview page is a JS-rendered
SPA with no server-side content, so these facts were pulled via the Kaggle API and by
downloading + inspecting the actual data, not by reading rendered prose on the page. If the
page's written sections — e.g. a longer "Description"/"Data" writeup, Discussion tab, or Rules
tab prose — ever need quoting verbatim, open the page in a logged-in browser; the API does not
expose that free text.)

## 1. Task

**Classify a piece of text by which of 18 LLMs generated it.** This is authorship attribution /
stylometry applied to LLM outputs, not human-vs-AI detection — every row was written by *some*
LLM; the question is *which one*.

- Input: `text` — a prose passage (likely one response to one prompt).
- Output: `model` — one of 18 class labels (model names below).
- 18-class, single-label classification.

## 2. Data

Downloaded via `kaggle competitions download -c name-that-llm`. Files:

| file | rows | cols |
|---|---|---|
| `train.csv` | 2699 | `id, prompt_id, text, model` |
| `test.csv` | 3 | `id, text` |
| `sample_submission.parquet` | 3 | `id, model` |

**`test.csv` has only 3 rows.** That's not a bug — it's a strong signal this is (or behaves like)
a **code competition**: the public `test.csv` is just a tiny stub/sample, and real scoring happens
on a hidden test set when a notebook is submitted/rerun on Kaggle's side. Don't assume local CV on
`train.csv` alone will match the leaderboard; treat the 3-row test.csv only as a schema example.
**Confirm this on the Kaggle "Code Requirements" / Rules tab before the deadline** (login needed —
the API doesn't expose that section's text).

### train.csv structure
- `id`: 12-char hex string, unique per row.
- `prompt_id`: `p001`–`p150`, 150 unique prompts. Each prompt was answered by (almost) all 18
  models — **only one gap**: `p002` has 17 models instead of 18.
- `text`: length ranges 230–1900 chars, mean ≈755, std ≈377.
- `model`: the label. Each of 18 classes has exactly 150 rows, **except `claude-fable-5` (149)** —
  this is the `p002` gap. So classes are near-perfectly balanced (150/150/.../149).

### The 18 classes (models)
```
claude-fable-5        claude-opus-4-6       claude-opus-4-8      claude-opus-5
claude-sonnet-5        gemini-3.1-pro-preview  gemini-3.6-flash    gemini-3.7-flash
gemini-3.8-flash       glm-5.3                 glm-5.3-flash       gpt-5.5
gpt-5.6-luna           gpt-5.6-sol             gpt-5.6-terra        gpt-6-astra
kimi-k3                qwen3.8-max
```
Three families with multiple sibling versions each (Claude x5, Gemini x4, GPT x5) plus
Qwen/GLM/Kimi singles — note some pairs are **very close siblings** (e.g. `gpt-5.6-luna` vs
`gpt-5.6-sol` vs `gpt-5.6-terra`; `claude-opus-4-6` vs `claude-opus-4-8` vs `claude-opus-5`).
Expect these intra-family pairs to be the hardest confusions — budget error analysis time there.

### test.csv / submission format
- `test.csv` columns: `id, text` only — **no `prompt_id` at inference time**. Any feature relying
  on prompt identity/topic won't transfer; features must come from the text itself.
- `sample_submission.parquet` expects one **hard label** per id (`id, model`), not class
  probabilities — so the metric is computed on predicted labels, not probabilities.

## 3. Evaluation metric

**Balanced Accuracy Score** (confirmed via Kaggle API `evaluation_metric` field, not just
inferred). Balanced accuracy = average of per-class recall across all 18 classes. Because
classes are already ~balanced in train, balanced accuracy ≈ plain accuracy *on this train set* —
but the hidden test set's class balance is unknown, so balanced accuracy still matters: a model
that nails the easy classes and whiffs on the hard sibling-pairs will be penalized equally per
class, not weighted by frequency.

## 4. Timeline

- **Kaggle competition deadline:** 2027-01-14 23:59 (UTC, per API `deadline` field). Featured
  competition, reward **$50,000 USD**, 10,392 teams entered as of this writing.
- **Course/assignment deadline: end of day 2026-12-22** (per the assignment brief below) — this is
  an earlier, separate internal checkpoint, not the Kaggle deadline itself.
- Current leaderboard (as of 2026-12-19): top scores clustering ~0.83–0.84 balanced accuracy.
  Our account (`abidimahir`) has joined but **made no submissions yet** (rank 0).

## 5. Assignment deliverable (separate from the Kaggle deadline)

Due 2026-12-22: upload **one** file `A1_<rollnumber>.zip` containing:
1. `REPORT.md` or `REPORT.pdf` — max 4 pages + tables: approach, experiment table, findings,
   error analysis.
2. `notebook.ipynb` — best notebook so far, downloaded from Kaggle.
3. `kaggle.txt` — Kaggle username, team name, link to the Kaggle notebook.

The submission form separately asks for current public leaderboard rank and Kaggle Competitions
tier — check those live on kaggle.com right before submitting (tier is an account-level profile
stat not exposed via the API we used). See `submission/` for templates.

## 6. Rules (confirmed via Kaggle API `competitions_list` full field dump)

- **`isKernelsSubmissionsOnly: True`** — confirmed code competition: the hidden test set is
  scored by an official notebook rerun, not a raw CSV/parquet upload.
- **`maxDailySubmissions: 5`** — this applies only to the official "Submit to Competition"
  action (on kaggle.com, or whatever triggers the scored rerun). It does **not** apply to
  pushing/running a kernel via `kaggle kernels push` for local CV validation — those don't
  consume submission slots, so iterate freely there and only spend an actual submission once
  CV looks solid.
- `maxTeamSize: 5`, `mergerDeadline`/`newEntrantDeadline`: 2027-01-06.
- Public leaderboard pulled in full (10,396 teams, via `kaggle competitions leaderboard
  --download`): **bronze cutoff ≈ 0.747 balanced accuracy** (top 10%); top 1% is only 0.757.

## 7. What we still haven't confirmed (needs a logged-in browser read of the page)

- Full written "Description"/"Data" tab prose (if there's more context on how the data was
  generated, e.g. prompt topics/sources, temperature settings).
- Whether internet access is actually permitted during the official scored rerun (the kernel's
  own `enable_internet` setting may not reflect what's allowed at scoring time for a code
  competition — many disable it). Top public notebooks loading large pretrained models
  (Qwen3.8-27B etc.) almost certainly attach them as Kaggle "Model" resources rather than
  downloading over the internet at runtime, which works regardless of this setting — safer
  default to follow if we add pretrained-model features ourselves.
- Discussion tab — worth skimming for community findings (e.g. which model pairs are
  confusable, any data leakage notes) before building further.

Revisit this section once someone opens the page logged in, or via Kaggle's `/data` and
`/rules` tabs.
