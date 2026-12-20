# Approaches index

One subfolder per distinct approach. Each subfolder should have its own `notes.md` (what/why)
and `notebook.ipynb` (or `.py` scripts). Mirror results into `docs/HISTORY.md`'s experiment table.

| Folder | Idea | Status |
|---|---|---|
| `01_eda_baseline/` | EDA + TF-IDF (word/char n-gram) + stylometric features + Logistic Regression, GroupKFold by `prompt_id` | done — CV 0.3289, sibling confusion is the bottleneck |
| `02_prompt_group_assignment/` | Same classifier + Hungarian-algorithm joint assignment over inferred prompt groups | done — CV 0.4138 practical (0.4178 oracle ceiling), clustering ARI 0.985 — validated and kept |
| `03_hierarchical_plus_assignment/` | Family→sibling hierarchical classifier, combined with attempt 02's assignment layer | done — **regressed** (0.4101 vs 0.4138 practical). Negative result, abandoned. See `docs/HISTORY.md`. |
| `04_regularization_tuning/` | Sweep `C` for the proven attempt 02 pipeline | done — negligible gain (0.4141 vs 0.4138 at C=5.0). Confirms classical-feature ceiling reached. |
| `05_pretrained_embeddings/` | Add `all-MiniLM-L6-v2` sentence embeddings alongside TF-IDF+stylo, same classifier+assignment | done — CV 0.4275 (best CV), but **real LB 0.317 — worse than attempt 01's 0.341**. See attempt 06. |
| `06_embeddings_no_grouping/` | Same as 05 but grouping/assignment forced off (isolation test) | done — real LB 0.327 (better than 05, still worse than attempt 01). **Grouping confirmed harmful on real LB; embeddings alone don't clearly beat the plain baseline either.** Real leaderboard best remains attempt 01 (0.341). |

**Current best on the real Kaggle leaderboard: attempt 01, public score 0.341.** CV scores for
attempts 02/05 looked better but did not transfer — see `docs/HISTORY.md` attempt 06 for the
investigation. Do not trust CV improvements from the grouping layer going forward.
