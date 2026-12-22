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
| `06_embeddings_no_grouping/` | Same as 05 but grouping/assignment forced off (isolation test) | done — real LB 0.327 (better than 05, still worse than attempt 01). **Grouping confirmed harmful on real LB; embeddings alone don't clearly beat the plain baseline either.** |
| `07_finetuned_transformer/` | Fully fine-tuned `deberta-v3-base` classifier, our own work | done — **underperformed**. v1 CV 0.2041 (underfit), v2 CV 0.2952 (properly trained, still below attempt 01's 0.3289). Not submitted. Abandoned. |
| `08_public_notebook_replication/` | **Fork of a public Kaggle notebook** (27B-param quantized LLM reader + LLM-judge probes + exact-DP prompt-group posterior + Gaussian calibration) — **not our own work** | done — official **public LB 0.754**, reproduces the original author's claimed score exactly. Not designed/trained/understood by us end-to-end; see `docs/HISTORY.md` and `docs/VIVA_PREP.md` for the full disclosure note. |
| `09_public_0755_reproduction/` | Credited fork of kozykappa's public 0.755 notebook (Kimi probe 0.08 + per-stage time guards), not our own work | done — **public LB 0.755** (Sanaa) |
| `12_whodunit_v3_reader_blend/` | Attempt 10's base + **our topic-centred frozen Qwen3-0.6B/1.7B reader**, blended into infer.py at w=0.2 with a fail-safe gate | **public LB 0.737, negative result** (0.020 below attempt 10). Cause: the hidden test has ~2 passages per prompt, so prompt-group centring does not apply. See `docs/HISTORY.md` 22 Dec (Sanaa) |
| `13_0758_line_reproduction/` | Credited reproduction of the public 0.758 line (lightningv08 Flash Pairs), assignment submission and capstone reference ceiling | submitted 22 Dec — pending (Sanaa) |

**Current best on the real Kaggle leaderboard: attempt 08, public score 0.754 (forked public
notebook — not our own work).** Our own best original-work submission is attempt 01, public score
0.341. CV scores for attempts 02/05 looked better but did not transfer — see `docs/HISTORY.md`
attempt 06 for the investigation. Do not trust CV improvements from the grouping layer going
forward.
