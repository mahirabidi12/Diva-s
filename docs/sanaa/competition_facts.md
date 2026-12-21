# Name That LLM — Competition Facts (from Overview / Data / Rules pages, pasted 2026-11-26)

## Basics
- Full title: "Name That LLM – Identify the Model Behind the Text". Sponsor: Google LLC; hosted by Kaggle. Featured code competition.
- Prize pool: **$50,000** ($5k each for places 1–10). This settles the $50k vs $75k question from the search results.
- Participation as of 2026-11-26: 17,598 entrants, 7,906 participants, **7,172 teams**, 105k submissions.
- Data licence: CC BY-SA 4.0. Winning solutions must be released under an open-source licence (CC-BY 4.0 / OSI-approved) and come with a write-up others can reproduce.

## Timeline (11:59 PM UTC)
- Start: 2026-10-14
- **Entry + team-merger deadline: 2027-01-06**. Accept the rules before then.
- **Final submission deadline: 2027-01-13**

## Task & metric
- 18-way authorship attribution; ~4,000 hidden test passages; **test prompts are not in train**; passages are 40–250 words, with lengths varied randomly.
- Organizers say directly: "You can't rely on simple character-count shortcuts or topic keywords."
- Metric: **balanced accuracy** (mean recall across the 18 models).
- **The number of test passages per model is NOT equal, and the model mix differs between the public and private leaderboards.**
  - So the test set probably does *not* contain all 18 models for every prompt. The Hungarian one-per-model assignment should be *soft*: at most one passage per model per prompt group, not exactly one. Confirm with leaderboard experiments.
  - Don't over-tune to the public leaderboard; trust prompt-grouped CV.
- Light cleanup only (e.g., a **bold** wrapper around a whole passage was removed). Everything else is the raw model output.

## Submission / code requirements
- Notebook reads `/kaggle/input/competitions/name-that-llm/test.csv` and writes `submission.parquet` (columns `id, model`; every id exactly once; no nulls; only the 18 valid labels).
- In interactive sessions test.csv has example rows only. Submitting reruns the notebook on the full hidden test set.
- CPU or GPU notebook **≤ 9 h**, **internet disabled**. Any pretrained model must be attached as a Kaggle Dataset/Model.
- **Free, public external data and pretrained models are allowed.** Paid data or tools only if the cost is "reasonable" for every participant.
- 5 submissions/day; pick 2 final submissions. Max team size **5**.

## Rules that matter for the course project
1. **Don't redistribute the competition data.** No `train.csv` in a public GitHub repo, report appendix or demo. Use `.gitignore`. Show only short example snippets.
2. **No private code sharing outside the team** during the competition (until 2027-01-13). If classmates are on *other* Kaggle teams, we can't swap code with them privately; public Kaggle notebooks/forums are fine. Submitting the course report to the instructor should be OK, but keep the repo private until the competition ends.
3. **No hand-labelling of the test data** (Rule 4b).
4. Generating extra training data via LLM APIs is a grey area: it costs money, and the data must be "publicly available and equally accessible". If we do it, publish the generated set as a public Kaggle dataset, or avoid it. Open-weight models (Qwen/GLM/Kimi) don't match the hidden API versions anyway.
5. Open-source code we use must carry an OSI licence that allows commercial use (sklearn, HF transformers: OK).
