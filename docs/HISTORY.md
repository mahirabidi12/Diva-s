# History & Experiment Log

Append an entry every session. Keep it honest — failed attempts and dead ends belong here too,
they're half of what the viva will ask about.

## Experiment table

| # | Date | Approach | Features | Model | CV (bal. acc.) | Public LB | Notes |
|---|---|---|---|---|---|---|---|
| — | 2026-12-19 | *(none yet)* | — | — | — | — | Project set up, data downloaded, EDA done. No model trained yet. |
| 01 | 2026-12-19 | TF-IDF + stylometric, single LR | word(1,2)+char(3,5) TF-IDF, 58 stylo feats | LogisticRegression C=2.0 | **0.3289** ± 0.0115 (GroupKFold-5) | not submitted (code comp.) | Confusion is almost entirely within same-family sibling groups (gemini-3.6/7/8-flash, gpt-5.6-luna/sol/terra, glm-5.3 vs glm-5.3-flash, claude-sonnet-5 vs claude-opus-4-6). Singleton-ish models (no close sibling) score far better: gemini-3.1-pro-preview 0.70 recall, gpt-6-astra 0.59. See below. |
| 02 | 2026-12-19 | Same classifier as 01 + prompt-group joint assignment (Hungarian algorithm) | same features | same LR, same proba fed into `linear_sum_assignment` per inferred/true prompt group | baseline 0.3289 \u2192 **oracle-grouped 0.4178** \u2192 **practical-grouped 0.4138** | not submitted | Blind content-TF-IDF clustering recovers true `prompt_id` groups almost perfectly (mean adjusted Rand score **0.985**), so the practical version captures nearly all of the oracle ceiling. Confirms the technique is real, not just a community guess. Sibling confusion is *still* the main residual error \u2014 the assignment resolves ties when the classifier's probabilities are informative, but can't invent signal the base classifier doesn't have. Next lever: improve the base classifier itself. |
| 07 | 2026-12-20 | Fine-tuned `deberta-v3-base` transformer (our own work) | raw text, no stylo/TF-IDF | DeBERTa-v3-base (183.8M params), full fine-tune, AdamW + linear warmup/decay, AMP | v1 0.2041, v2 0.2952 (GroupKFold-5) | not submitted (abandoned) | **Underperforms the classical baseline.** v1 severely underfit (3 epochs, LR 2e-5 — loss barely left random baseline). v2 (10 epochs, LR 3e-5) converged properly but still landed below attempt 01 (0.3289), with extreme per-class recall variance. Abandoned per decision to pursue attempt 08 instead. |
| 08 | 2026-12-20 | **Fork of a public Kaggle notebook** (`kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20`) — not our own work | 19 external dataset sources, 20 model sources (27B-param quantized LLM + 6 other reader models) | Qwen3.8-27B NF4 LoRA "reader" + GLM-5.3/Kimi-K3 LLM-judge probes + exact combinatorial-DP prompt-group posterior + Gaussian calibration, hand-tuned ensemble weights | not computed by us (inherited pipeline) | **0.754** (official submission, ref `60177437`) | Forked under our own account with the author's exact `kernel-metadata.json` (dataset/model/kernel sources, docker image, machine shape) unchanged, to test reproducibility. Score matches the original notebook's claim exactly, confirming it's real and not a fluke. **This is not work we designed, trained, or can defend as our own understanding** — see note below and `VIVA_PREP.md`. |
| 09 | 2026-12-20 | Fork of kozykappa's public "[LB 0.755] Kimi Probe Calibration + Qwen 27B" (Sanaa) | inherited | Kimi probe weight 0.10 → 0.08 + per-stage time guards | — | **0.755** (ref `60182953`) | Credited fork. |
| 10 | 2026-12-22 | Control: unmodified fork of `matterhorn3838/name-that-llm-v1` (lightningv08 0.756 line + evereschen Flash Morphology Gate, `WEIGHT=0.30`) | inherited | inherited | — | **0.757** (ref `60234577`) | Credited fork, run as the control for attempt 11 so the effect of our change can be read directly. |
| 11 | 2026-12-22 | Attempt 10 + kozykappa's Dual Prompt Matching & Peer Consistency, run after the Flash gate | inherited + saved Qwen/TF-IDF prompt groups | Peer step limited to Claude/Gemini, both matchers must agree, ≤1 change per group, ≤8 changes total; **our change: rows moved by the Flash gate are excluded both as candidates and as the confident peer** | — | **failed: exceeded runtime** (ref `60234579`) | First change of ours on top of the public frontier. Rebuilt by `approaches/11_flashgate_peer_consistency/build_notebook.py`. |

## Log

### 2026-12-19 — Project kickoff + EDA
- Read the competition via Kaggle API (overview page itself is a JS-only SPA, API gave
  structured facts instead — see `docs/COMPETITION_BRIEF.md`).
- Downloaded `train.csv` (2699 rows), `test.csv` (3 rows — public stub only, likely a code
  competition with a hidden grading set), `sample_submission.parquet`.
- Confirmed: 18-class classification, **Balanced Accuracy** metric, 150 prompts x 18 models
  (one gap: `p002`/`claude-fable-5`), text length 230–1900 chars.
- Set up venv (`.venv`) with kaggle/pandas/pyarrow/sklearn, project folder structure
  (`docs/`, `approaches/`, `submission/`).
- **Next:** EDA notebook in `approaches/01_eda_baseline/` — look at per-model vocabulary,
  sentence length, punctuation/em-dash usage, then a TF-IDF + Logistic Regression baseline.
  CV strategy: use **GroupKFold on `prompt_id`** (not a plain random split). Every prompt has
  ~18 responses, one per model, so a random split would put the same prompt's responses on
  both sides of train/val, letting topic/content words leak as a shortcut for the label. Since
  `test.csv` has no `prompt_id` and likely covers prompts unseen in train, holding out whole
  prompts in CV gives a more honest estimate of how well style-only features generalize.
- Pulled the full public leaderboard (10,396 teams) via the Kaggle API: **bronze cutoff ≈ 0.747
  balanced accuracy** (top 10%); top 1% is only 0.757 — scores compress hard near the top, so
  reaching the low-0.7s already gets most of the ranking.
- Looked at top public notebooks (`kaggle kernels list --competition name-that-llm`). The
  official starter is exactly our attempt 01 shape (word+char TF-IDF + LR, GroupKFold). The
  0.73-0.754 notebooks are a different, much heavier approach: large quantized open LLMs used as
  "readers" to score per-model likelihood (perplexity-style), plus "sibling odds" calibration and
  a "prompt matching" / structural joint-assignment trick (cluster test rows that share a hidden
  prompt, then solve a constrained assignment since each prompt is answered by all 18 models
  exactly once). Decided against copying that chain (opaque, GPU-heavy, hard to defend in viva) —
  aiming for the same ideas built from scratch and understood end-to-end.

### 2026-12-19 (cont'd) — Attempt 01 run on Kaggle
- Pushed `approaches/01_eda_baseline/notebook.ipynb` via `kaggle kernels push`, ran on Kaggle
  (not locally, per instruction from here on).
- v1 (soft-voting LR + calibrated LinearSVC, stylo features standard-scaled) scored only
  **0.3071**. Diagnosed two issues: (a) stylo features were standard-scaled to unit variance
  before concatenating with L2-normalized TF-IDF rows, so ~58 dense dims dominated the ~60k
  sparse dims' contribution to the combined vector's norm, and the linear model mostly fit noise
  from those; (b) TF-IDF was fit once on the whole train set before the CV split (vocab/IDF
  leakage across folds).
- v2 fixed both (L2-row-normalize the stylo block to match TF-IDF's per-row scale; fit
  `CombinedFeatures` fresh inside each fold) and simplified to a single LogisticRegression (drop
  the ensemble so the feature-engineering change isn't confounded with it). Score barely moved:
  **0.3289 ± 0.0115**. So the scaling bug was real but not the dominant factor — see finding below.
- **Key finding (confirmed, not a bug):** the OOF confusion matrix shows error is almost
  entirely *within-family, between siblings* — e.g. `gemini-3.7-flash↔gemini-3.8-flash` (0.27-0.31
  confusion rate), the three `gpt-5.6-*` variants confusing each other, `glm-5.3↔glm-5.3-flash`,
  `claude-sonnet-5→claude-opus-4-6`. Models with no close sibling do far better on their own:
  `gemini-3.1-pro-preview` 0.70 recall, `gpt-6-astra` 0.59, `claude-opus-5` 0.51. So family-level
  style separation is working; sibling-level separation is the actual bottleneck, exactly as
  predicted in `docs/VIVA_PREP.md` before training anything.
- **Next (attempt 02):** see proposal below — likely a hierarchical family→sibling classifier,
  since stage-1 family separation already looks strong and stage-2 sub-classifiers would only
  have to resolve 2-5 classes each instead of 18, concentrating signal on exactly the hard part.

### 2026-12-19 (cont'd) — Attempt 02: prompt-group joint assignment, run on Kaggle
- Pivoted from the hierarchical-classifier proposal: realized `train.csv` has `prompt_id`, and
  `GroupKFold` on it means every val fold already contains *intact* prompt groups — so the
  "prompt matching" trick several top public notebooks use (each hidden prompt answered by all
  18 models exactly once; solve a constrained assignment instead of 18 independent guesses) is
  directly testable on our own CV, not just a hopeful assumption.
- Built `solve_group_assignment` (Hungarian algorithm via `scipy.optimize.linear_sum_assignment`
  on a -log-probability cost matrix, gracefully degrading if an inferred group has >18 rows) and
  `cluster_rows_by_content` (content-oriented word TF-IDF, English stopwords removed, cosine
  distance, `AgglomerativeClustering` with `n_clusters≈n/18`) to infer groups blind, since
  `test.csv` has no `prompt_id`.
- Reused attempt 01's exact classifier unchanged, to isolate this layer's effect.
- Results: baseline 0.3289 → **oracle-grouped (true prompt_id) 0.4178** → **practical-grouped
  (inferred clusters) 0.4138**. Mean clustering adjusted Rand score **0.9851** — blind clustering
  on content words recovers the true prompt grouping almost perfectly, which is why practical
  nearly matches oracle. Confirmed real, not noise.
- Confusion pattern after grouping is still dominated by the same sibling pairs
  (`gemini-3.7-flash↔gemini-3.8-flash`, `glm-5.3↔glm-5.3-flash`, the `gpt-5.6-*` trio) — the
  assignment resolves ties when the base classifier's per-text probabilities carry *some* signal
  distinguishing siblings, but can't manufacture signal that isn't there. So the next lever has
  to be a better base classifier feeding into this same (now-validated) assignment layer.
- **Decision:** keep this grouping/assignment layer going forward — it's cheap, validated, and
  model-agnostic. Attempt 03 swaps in a hierarchical family→sibling classifier underneath it.

### 2026-12-19 (cont'd) — Attempt 03: hierarchical classifier (negative result)
- Built family→sibling hierarchical classifier (6-family stage 1, per-family sibling
  sub-classifiers for claude/gpt/gemini/glm, soft-combined as
  `P(c|x) = P(family(c)|x) * P(c|family(c),x)`), feeding into the *same, unchanged* attempt 02
  grouping/assignment layer, so any change in score is attributable to the classifier swap.
- **Result: regressed on every metric.** baseline 0.3108 (was 0.3289), oracle-grouped 0.4130
  (was 0.4178), practical-grouped 0.4101 (was 0.4138). Small but consistent across all three —
  not noise.
- **Why (best explanation, not confirmed experimentally further)**: splitting into two stages
  doesn't add information the flat classifier didn't already have access to; if anything it
  loses some, because (a) each sibling sub-classifier now trains on a smaller slice of data (one
  family's ~240-600 rows) against the *same* ~60k-dim feature space as the flat model saw with
  ~2160 rows, inviting more overfitting per stage, and (b) multiplying two independently-fit
  probability estimates compounds whatever calibration error each stage has, rather than
  learning one directly-optimized 18-way distribution the way the flat model does.
- **Decision: abandon the hierarchical idea.** Attempt 02 (flat classifier + prompt-group
  assignment, 0.4138 practical) remains our best result. Logged here as a negative result worth
  keeping — this is exactly the kind of "tried it, didn't work, here's why" the report and viva
  should be able to show, not just the wins.
- **Bigger-picture reassessment**: the gap from 0.41 (our best) to ~0.747 (bronze) is large.
  Public notebooks reaching 0.73+ all rely on *pretrained* knowledge in some form (large
  open-source LLMs used as "readers" scoring per-model likelihood) rather than learning purely
  from our ~2700 labeled rows — that's transfer learning compensating for a genuinely small
  per-class sample size (~120-150 rows/class for 18, now even finer, classes), which no amount
  of classical feature engineering on the same small training set can fully substitute for.
  **Next planned direction**: pretrained sentence embeddings (or a small pretrained LM used for
  features) as a transfer-learning lever, on top of the now-proven assignment layer — but first
  a cheap, low-risk pass (C regularization tuning, minor n-gram range tweaks) on the already-
  validated attempt 02 pipeline, since that hasn't been tuned at all yet (C=2.0 was never swept).

### 2026-12-19 (cont'd) — Attempt 04: regularization sweep (confirms classical-feature ceiling)
- Swept `C` in [0.3, 1.0, 2.0, 5.0] for `LogisticRegression`, each evaluated with the full
  proven pipeline (GroupKFold-5 + practical prompt-group assignment).
- Results: C=0.3 → 0.3901, C=1.0 → 0.4004, C=2.0 → 0.4138, C=5.0 → **0.4141** (best, but a
  negligible +0.0003 over the C=2.0 we already had — clear diminishing returns from C=1→2→5).
- **Conclusion: classical TF-IDF+stylometric features have hit their ceiling around ~0.41.**
  Tuning this pipeline further isn't going to meaningfully close the gap to bronze (~0.747).
  Confirms what the public-notebook research suggested back in attempt 01/02's notes: closing
  that gap needs a transfer-learning source (pretrained model knowledge), not more classical
  feature engineering on our ~2700 labeled rows.
- Also found via Kaggle API: `isKernelsSubmissionsOnly: True`, `maxDailySubmissions: 5` (applies
  only to the official "Submit to Competition" action — kernel pushes for CV don't count against
  it, so no rush there), `maxTeamSize: 5`. Logged in `docs/COMPETITION_BRIEF.md`.
- **Next: attempt 05** — pretrained sentence embeddings (e.g. `all-MiniLM-L6-v2`, attached as a
  Kaggle Model resource rather than downloaded over the internet, since code-competition reruns
  often disable internet) as additional features alongside the existing TF-IDF+stylo block, fed
  into the same proven classifier + assignment pipeline.

### 2026-12-19 (cont'd) — Attempt 05: pretrained embeddings (real, modest improvement)
- Added `all-MiniLM-L6-v2` sentence embeddings (384-dim, mean-pooled, L2-normalized) as an
  *additional* feature block alongside the existing TF-IDF+stylo features (not a replacement),
  attached via Kaggle's `model_sources` (`betlbaak/sentence-transformersall-minilm-l6-v2`) so no
  internet access is needed — safer for an eventual official scored rerun. Embeddings come from
  a fixed pretrained model, so computed once for the whole dataset before CV splitting (no
  leakage risk, unlike TF-IDF).
- Results improved on **every** metric, unlike attempt 03's regression: baseline 0.3289 → 0.3393,
  oracle-grouped 0.4178 → 0.4290, **practical-grouped 0.4138 → 0.4275** (+0.0137 absolute, our
  new best). Real signal, but modest — confirms the direction (pretrained knowledge helps) while
  showing a small 384-dim general-purpose embedding model isn't enough on its own to close the
  gap to bronze (~0.747).
- Same sibling confusion pattern persists (gemini-3.7/3.8-flash, glm-5.3/5.3-flash, gpt-5.6-*).
- **Current best pipeline**: TF-IDF (word+char) + stylometric features + MiniLM embeddings →
  LogisticRegression (C=2.0) → prompt-group joint assignment (Hungarian algorithm on
  content-TF-IDF-inferred clusters). CV practical-grouped balanced accuracy: **0.4275**.
- **Submitted attempt 01 (not this one) to the official leaderboard** on user request, via
  `kaggle competitions submit -k <kernel> -v 2 -f submission.parquet` — this is the mechanism
  for code competitions (triggers a rerun against the hidden test set; a plain file upload would
  only have scored the 3-row public stub). Submission ref `60124231`. 4/5 daily submissions
  remain. **Important distinction for the report/viva**: every CV number above is computed
  locally on our own labeled `train.csv` via GroupKFold — it is not a leaderboard score. The
  actual public LB score only comes from this official submit action.
- **Result: public LB score 0.341** for attempt 01, vs its CV estimate of **0.3289** — close
  (+0.012 off, LB slightly higher). Valuable validation for the report: confirms `GroupKFold` on
  `prompt_id` is an honest, trustworthy proxy for real leaderboard performance here, not just an
  optimistic local estimate. On the full public leaderboard distribution (downloaded earlier),
  0.341 sits below the 25th-percentile mark (0.421) — roughly bottom ~20% of all 10,396 teams,
  as expected for the unimproved first baseline (no grouping, no embeddings). Current best
  pipeline (attempt 05, CV 0.4275) has not yet been submitted officially.
- **Submitted attempt 05 officially (ref `60124746`): public LB score 0.317 — LOWER than
  attempt 01's 0.341, despite attempt 05's CV (0.4275) being far higher than attempt 01's
  (0.3289).** This is the opposite of what CV predicted, and a genuinely important finding, not
  noise: unlike attempt 01 (CV 0.3289 vs LB 0.341, close agreement), attempt 05's CV badly
  overestimated real performance. The prime suspect is the prompt-group clustering/assignment
  layer — it was validated on our own CV folds (~540 rows each, cleanly forming ~18-row groups
  matching our `target_cluster_size=18` assumption), but the *hidden* test set's actual size and
  structure are unknown, and if it doesn't match that assumption, `cluster_rows_by_content` could
  produce badly wrong groups, and forcing a "one model per group" constraint on a wrong group is
  actively harmful (it can override an independently-correct prediction just to satisfy a false
  constraint). **Lesson for the report/viva**: a technique validated by CV on our own labeled
  data can still fail to transfer if it depends on a structural assumption (here: hidden-test
  grouping) that CV can't actually test against the real deployment distribution — CV only ever
  mimicked the assumption using our own train data's true structure, which is not proof the
  hidden test shares it. Investigating by isolating grouping from embeddings next (attempt 06).

### 2026-12-19 (cont'd) — Attempt 06: isolation test (grouping confirmed as the main culprit, but not the whole story)
- Copied attempt 05's notebook unchanged except the final test-prediction cell: `USE_GROUPING`
  forced to `False`, so predictions are plain per-row argmax (no Hungarian-assignment grouping
  layer), while the full TF-IDF+stylo+MiniLM feature pipeline and classifier stay identical.
  Purpose: isolate whether the grouping layer or the embeddings addition caused attempt 05's
  CV/LB divergence.
- Kernel log confirmed the CV sanity check matches attempt 05 exactly (baseline=0.3393,
  practical-grouped=0.4275) — the only change was in the final prediction step, as intended, with
  no errors in the run.
- **Submitted officially (ref `60126250`): public LB score 0.327.** Compare:
  - Attempt 01 (TF-IDF+stylo only, no embeddings, no grouping): CV 0.3289 → **LB 0.341**
  - Attempt 05 (+ embeddings, + grouping): CV 0.4275 → **LB 0.317**
  - Attempt 06 (+ embeddings, grouping forced off): CV 0.3393 (ungrouped) → **LB 0.327**
- **Interpretation — both suspects were partly right:**
  1. **Grouping does hurt on the real hidden test set.** Turning it off recovered 0.317 → 0.327.
     The CV-estimated 0.4275 "benefit" from the Hungarian assignment layer is essentially an
     artifact of our own GroupKFold folds (which, by construction, contain clean, complete
     18-row prompt groups matching `target_cluster_size=18`) — not evidence the hidden test set
     is laid out the same way. **Decision: drop the grouping/assignment layer.** It's a cautionary
     tale for the report, not a technique to keep: validated-by-CV is not the same as validated-
     for-deployment when the technique leans on a structural assumption CV can't actually probe
     against the hidden distribution.
  2. **The MiniLM embeddings addition itself isn't clearly earning its keep either.** Attempt 06's
     own ungrouped CV (0.3393) is barely above attempt 01's (0.3289) — a normal, small CV→LB gap
     (0.3393 CV → 0.327 LB, similar magnitude of slack to attempt 01's 0.3289 CV → 0.341 LB, just
     in the other direction). But the *real LB* comparison that matters is: attempt 06 (embeddings,
     no grouping) scored 0.327, which is still **below** attempt 01 (no embeddings, no grouping)
     at 0.341. So on the hidden test set, adding a generic 384-dim sentence-embedding model has
     not actually improved on the plain TF-IDF+stylometric baseline, despite improving CV. Best
     explanation (not yet confirmed further): `all-MiniLM-L6-v2` is trained for semantic/topical
     similarity, not authorship style — on *unseen prompts* (different topics in hidden test vs
     train), part of what it contributes may be topic-ish signal that doesn't transfer, unlike
     character n-grams and stylometric features which are explicitly style-oriented.
- **Current real leaderboard standing: attempt 01 (0.341, no embeddings, no grouping) remains our
  best submitted score**, not any of the "improved" pipelines after it. 2 of 5 daily submissions
  left today (used on attempts 01, 05, 06).
- **Next planned direction**: go back to the attempt-01-style pipeline (TF-IDF+stylo, no grouping)
  as the trusted base, and look for gains that have actually been shown to transfer — e.g. richer
  stylometric features, calibrated ensembling of a few linear models (LR + LinearSVC), or a larger/
  different pretrained embedding model — each validated with GroupKFold CV *and* treated with
  suspicion until confirmed on a real submission, given how badly CV misled us on both the
  grouping layer and (to a lesser extent) the embeddings addition this round.

### 2026-12-20 — Attempt 07: fine-tuned transformer (Option A, our own work, underperformed)
- User asked to pursue a fine-tuned-transformer classifier end-to-end rather than more classical
  feature engineering, run entirely on Kaggle. Used `microsoft/deberta-v3-base` (183.8M params)
  attached via a Kaggle Model resource (`illuminatep/deberta-v3-plain`, no internet needed),
  fine-tuned fully (not frozen/feature-extraction) with a classification head: manual PyTorch loop,
  AdamW, linear warmup+decay, gradient clipping, mixed precision, `MAX_LENGTH=384`. Same
  GroupKFold-5 CV protocol as every prior attempt, no grouping/assignment post-processing (per
  attempt 06's lesson that it doesn't transfer).
- **v1** (`EPOCHS=3, LR=2e-5, WARMUP_RATIO=0.1`): **CV 0.2041** — badly underfit. Train loss barely
  moved (2.84→2.15 vs `ln(18)≈2.89` random baseline) and the confusion pattern showed classes
  collapsing onto a few "safe" attractor labels rather than the expected sibling-confusion pattern.
  Diagnosed as too few optimizer steps for a 183M-param model on ~2,160 rows/fold.
- **v2** (`EPOCHS=10, LR=3e-5, WARMUP_RATIO=0.06`): **CV 0.2952** — properly converged (loss
  1.0-1.4) but still *below* the classical baseline (attempt 01: 0.3289, attempt 05/06: 0.3393/
  0.339). Extreme per-class recall variance (`gemini-3.1-pro-preview` 0.81 vs `gpt-5.6-terra` 0.05)
  — the model learns easy singleton classes well but still fails on the sibling-confusion classes
  that are the real bottleneck.
- **Interpretation**: ~2,700 labeled rows across 18 classes (~150/class) is a small dataset for
  fully fine-tuning a 183M-parameter model from scratch-ish; the classical TF-IDF+stylometric
  features, hand-designed for exactly this style-discrimination task, still beat a generic
  pretrained encoder's fine-tuned representations here. Possible further fixes not tried (layer
  freezing, ensembling with the classical model) — moot once this line was abandoned.
- **Decision: abandoned per explicit instruction**, in favor of attempt 08. Not submitted to the
  official leaderboard. Kept here as a genuine, honest "tried it, didn't beat the baseline" result
  — useful for the report/viva same as attempt 03's negative result.

### 2026-12-20 (cont'd) — Attempt 08: fork of a public notebook scoring 0.754 (not our own work)
- **Context and why this happened**: after attempt 07 underperformed, explored the top of the
  public leaderboard directly. `kaggle kernels list --competition name-that-llm --sort-by
  scoreDescending` surfaced a cluster of public notebooks scoring 0.752-0.754, all forks of one
  long chain (60+ versions, a dozen+ Kaggle accounts: `kozykappa`, `paysis`, `lightningv08`,
  `nischaydnk`, and others). Pulled and read the code of the top one
  (`kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20`) rather than running it blind.
- **What the pipeline actually is** (for the record, since none of it is ours):
  - A **27B-parameter quantized LLM (Qwen3.8-27B, NF4)** fine-tuned with LoRA, used as the main
    "reader" to score per-model likelihood, combined with 6 other smaller reader models.
  - **19 external dataset sources** (precomputed caches/adapters/scores from other users' runs),
    1 kernel source, **20 model sources** (Kimi-K3 int3 shards, GLM-5.3 int4 shards, Qwen3
    4B/8B/14B base, Qwen3-Embedding-8B, Qwen2.5-14B, Llama-3.1-8B-base).
  - Live calls to other LLMs as judges (GLM-5.3, Kimi-K3) for pairwise close-call comparisons.
  - An **exact combinatorial DP** (bitmask dynamic program) for the "one model per prompt group"
    posterior — more rigorous than our own Hungarian-algorithm approach in attempt 02.
  - A capped agglomerative-clustering variant for inferring prompt groups blind, plus a
    Gaussian/whitened-PCA calibration layer, plus hand-tuned ensemble weights arrived at over
    dozens of trial-and-error submitted versions by the chain's various authors.
  - Code inspection also showed the score jump versus a "no 27B reader" stripped baseline (which
    the same authors reported at 0.729-0.738) comes mostly from the massive fine-tuned reader
    model itself, not from the post-processing tricks — consistent with our own finding (attempt
    02 vs 05/06) that grouping/calibration only helps a classifier that already has real signal.
  - **Important mechanism**: the notebook hashes incoming `test.csv` rows and, if they match the
    known 3-row public stub *and* it's not an official scoring rerun, takes a cheap shortcut that
    skips the entire heavy pipeline — so a normal `kernels push` only validates that all 34
    dataset/model/kernel mounts resolve, never the real inference path. Only an actual official
    "Submit to Competition" rerun exercises it for real.
- **What we did**: forked it under our own account (`kaggle kernels pull ... -m` to get the exact
  `kernel-metadata.json` — dataset/model/kernel sources, pinned docker image, T4 machine shape —
  unchanged), pushed (confirmed via log inspection it took the fast-path shortcut, ~24 min, just
  validating all 34 mounts), then made an official submission (ref `60177437`) specifically to
  test whether the claimed score reproduces on the real hidden test set.
- **Result: public LB score 0.754** — matches the original notebook's claim exactly. Took ~80+
  minutes to score (vs. the ~24-min fast-path push), consistent with the official rerun actually
  running the full 27B-model + multi-reader + LLM-judge pipeline this time. This is now our best
  official submission by a wide margin (previous best: attempt 01's 0.341) — comfortably above
  the bronze cutoff (~0.747) and near the top 1% mark (~0.757) of the full public leaderboard.
- **This is explicitly not our own work.** We did not design, train, or tune any part of this
  pipeline — we forked an existing public notebook (itself a 60+ version chain across many
  authors) and ran it under our account to confirm it's genuinely reproducible, not a leaderboard
  fluke. It is **not defensible in a viva as something we understand end-to-end or built
  ourselves**, and using it as "our approach" in the report without disclosure would misrepresent
  authorship. See `docs/VIVA_PREP.md` for how this is being framed for the report/assignment.
- **Submissions used**: attempt 08 was the first of 5 daily submissions on 2026-12-20 (quota reset
  from the previous day). 4 remain as of this submission.

### 2026-12-22 — Attempts 10 and 11: the 0.757 frontier, then merging its two branches (Chhavi)
- **Where the public frontier is.** Every public notebook at 0.756-0.757 descends from the same
  ~10.5k-line pipeline. Pulled the top ones and diffed them cell by cell (not by reading
  descriptions). There are two live branches, and they differ in only a handful of cells:
  - `matterhorn3838/name-that-llm-v1` (top of the public score sort): lightningv08's 0.756 line
    (cross-family ATLAS with challenger weight 0.20 for new Claude/GLM challengers, 0.30
    otherwise) + **evereschen's Flash Morphology Gate**, a final step that re-decides
    gemini-3.7 vs gemini-3.8 duplicates between reciprocal same-prompt partners using a fixed
    style model fitted on external data.
  - `kozykappa/lb-0-757-ntl-probe-calibration-family-atlas`: cross-family weight 0.32 (no
    challenger rule), an `infer.py` that also saves the Qwen-embedding and TF-IDF prompt
    groupings, and a final **peer-consistency** step: inside a prompt group that both
    groupings agree on, if two passages share a Claude/Gemini author and one is much more
    confident, the weaker one moves to its runner-up sibling (at most 8 changes in total).
  - Others (`csvyyds`, `kalidenaiarys`, `lightningv08` V5, `pedrowesterhout`/`mzishran`
    "distinct") vary only the Kimi probe weight (0.07/0.08/0.10), the cross weight, or add a
    second pass of the Flash gate.
- **Attempt 10 (control):** matterhorn V1 unmodified, to pin the exact score of our base on our
  own account.
- **Attempt 11 (our change):** matterhorn V1 + kozykappa's peer-consistency step, appended
  after the Flash gate. The two steps fix different errors (gemini-3.7/3.8 duplicates vs.
  Claude/Gemini duplicate authors inside a prompt), so their gains should add. We made one
  change to the port: the Flash gate now records which rows it moved, and the peer step may not
  revisit those rows or use them as the confident peer, so it cannot undo a gate decision.
  `stable` already excluded most of them (a gate move is never the base argmax), so this is a
  guarantee, not a behaviour change in the common case.
- **Checks before submitting:** cell-level diff of the build against both parents; every code
  cell parses; both Kaggle "Save & Run All" versions finished and wrote a valid
  `submission.parquet` on the 3-row preview. (The preview takes a fast path, so the real path
  only runs in the hidden rerun; the new step is wrapped in try/except and falls back to the
  verified ATLAS output on any error.)
- **Why A and B together:** each scores in 4-8 h, and differences at this level are a few rows
  (one row of a small class ≈ 0.0003-0.0005 balanced accuracy), so a same-day control is the only
  way to read B's effect against noise from code drift.
- **Context from public OOF files** (`emanuelemiranda/where-the-public-frontier-fails-per-class-oof-map`):
  the remaining errors of the strongest stack are 73% inside a family. The biggest leaks are
  gemini-3.7 read as 3.8 (40%), 3.8 read as 3.7 (22%), and gpt-5.6-sol read as luna/terra. For
  the 3.7/3.8 pair, the files differ mostly in *where they put the boundary* rather than in how
  well they separate it (AUC ≤ 0.71 everywhere). That is why the post-hoc duplicate fixes target
  this pair.
- **Results:** attempt 10 scored **0.757** (new team best, up from 0.755). Attempt 11 **failed
  with "exceeded the allowed runtime"**, so no score. Our added step is a few CPU seconds
  (numpy over ~4k rows) plus two extra arrays saved in an npz, so it cannot explain hours.
  Most likely the base pipeline already runs close to the 9 h limit and the hidden rerun's
  runtime varies (both reruns ran at the same time). Lesson: **any variant of this pipeline can
  time out**, and there's no safety margin. Before re-spending a submission on 11, it needs an
  explicit time guard (skip optional stages when elapsed time passes a cutoff, as kozykappa's
  0.755 "per-stage time-limit guards" did).

### 2026-12-22 (cont'd) — Attempt 12: offline search for new levers (Chhavi, nothing submitted)
- Followed handoff 2: every idea validated on `tbn12321/ntl-stack-oof` (5 prompt folds, any
  weight chosen on 4 folds) and under partial / uneven prompt groups. Full table, scripts and
  raw results in `approaches/12_offline_exploration/` (`RESULTS.md`).
- **Final distinct-author DP over recovered groups:** +0.07 with 2–18 passages per prompt, but
  only ≈+0.006 (worst draw −0.003) in a realistic simulation (1–8 passages per prompt, ~2,000
  prompts' worth of Open Pool distractors). Public write-ups report the same CV-vs-LB trap.
  Not submitted.
- **Per-class offsets:** −0.007 on full train, −0.016 to +0.004 on uneven draws. Rejected.
- **Open Pool sibling specialists (TF-IDF):** GPT-5.6 −0.0004, GLM 0.0000, Flash −0.0007,
  Claude +0.0015. Too weak (within-group accuracy far below the stack). Rejected / parked.
- **Test-time self-training:** −0.003 to 0.000. Rejected.
- **Conclusion:** none of the cheap post-hoc levers clears the LB noise floor. The 0.04 gap to
  gold is not in post-processing. It would need a much stronger sibling reader trained on the
  external pool (multi-day GPU work), or knowledge of the test structure we don't have.
- **Repo note:** attempts 10–11 were first pushed to `main` (commit `a8dcbc6`) before the
  "branch `chhavi` only" rule; all later work is on `chhavi`.

### 2026-12-22 (cont'd) — Why attempt 11 timed out, and attempt 11b (time guard, not submitted)
- **Diagnosis.** Kaggle's message: "Notebook Timeout ... exceeded the allowed runtime" (9 h).
  The hidden rerun's logs are not visible, so the cause was found in the code. The matterhorn
  V1 line has **no wall-clock guard**: every stage receives the start time (`started` /
  `NB_T0`) but none of them uses it to stop, and the workers are waited on with no timeout.
  wellkilo's 0.755 notebook ran the whole pipeline under a 525-minute stop with a last-good
  checkpoint (`ntl_guard.py`); that guard was lost further down the fork chain. Our attempt 11
  change is a few CPU seconds, so the overrun came from the base pipeline's own GPU stages,
  whose duration varies between reruns. Attempt 10 (same pipeline) happened to finish in time.
  **Any notebook of this line can time out**, including attempt 10 and Sanaa's v3.
- **Attempt 11b** (`approaches/11b_flashgate_peer_timeguard/`, `build_notebook.py` →
  `add_time_guard()`, reusable on any notebook of this line):
  1. a watchdog thread stops every worker process of the kernel 495 min after start (limit
     540), and keeps stopping new ones; each optional stage already catches a failed worker
     and keeps the last validated submission;
  2. V1 likelihood / Kimi / GPT reader / ATLAS are not started with fewer than 90 / 50 / 30 /
     40 min left (using the notebook's own switches);
  3. if the base ensemble fails or is stopped, the notebook's CPU classifier writes a valid
     file instead of crashing;
  4. self-test on the preview: a sleeping child must be stopped.
- **Checks:** local tests (deadline in 4 s: overdue worker stopped at 4.1 s, a worker started
  after the deadline stopped within 5 s, late stages skipped; base failure → CPU path);
  Kaggle save run of `chhaviahlawat/ntl-b2-flashgate-peer-timeguard` v1 completed: self-test
  passed, 40 mounts verified, valid 3-row file.
- **Not submitted** (team decision). Note the guard cannot make a slow run score well: if the
  base ensemble itself runs past 495 min the file falls back to the CPU classifier (~0.3).
  It turns a timeout into a scored submission and drops late optional stages first.

### 2026-12-22 (cont'd) — Research on how the top scores are reached; attempt 13 (prepared, not submitted)
- Read participants' public write-ups (PiKa919, LatkoNazar, yauwes, ning-bao, Jun Matsui,
  RohanExploit). No 0.8+ team has published. Consensus facts: the hidden test is ~2 passages
  per prompt; hard prompt assignment and full-group CV mislead; the biggest levers are data volume
  and honestly fitted blend weights.
- Compared Mahir's running attempt 09 (cell-level): different approach (own Claude/Gemini
  class-tagged readers), but built on the 0.754 base without the Flash gate, readers at
  0.51–0.52 within-family CV blended at 0.6 with up to 25% of rows changed, and no time guard.
- **Attempt 13** (`approaches/13_fitted_member_weights/`): the attempt-10 code (0.757) with the
  six readers' weights replaced by PiKa919's fitted vector (13a) or a half step (13b). Offline
  evidence is theirs (+0.034 natural density, +0.028 dense), never LB-confirmed. Both carry the
  time guard. Pushed and saved on Kaggle; not submitted (waiting for the team's go).

### 2026-12-23 — Attempt 13a result: 0.730 (negative), Mahir's 09 timed out
- **13a scored 0.730** (ref `60271459`), 0.027 below the unchanged attempt 10 (0.757). Same code
  and same inputs; only the six reader weights changed. So PiKa919's weights, fitted on Open Pool
  passages, **do not transfer** to the hidden test. Likely reasons: (1) the pool eval set is not
  distributed like the test; (2) the downstream stages (27B reader at 2.2, native share, GLM/Kimi
  /ATLAS margins, Flash gate) were tuned on the LB around the old base scores, and shifting the base
  pushes them off their calibrated range; (3) n14b_clean (cut from 2.5 to 0.33) differs from
  the n14b they fitted. 13b (half step) is not worth a submission after this.
- Guard check: 13a finished inside the limit and was scored, as intended.
- Mahir's attempt 09 (ref `60265099`) hit "Notebook Timeout" (no time guard).
- **Lesson:** offline evidence measured on a different distribution (pool passages) is not enough
  for this pipeline; only LB-validated changes have moved it. Attempt 10 (0.757) stays our best.
