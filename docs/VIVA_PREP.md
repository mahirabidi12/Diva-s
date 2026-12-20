# Viva Prep — Concepts + Q&A

Goal: be able to defend every choice in the report, not just report a score. Update this file
every time an approach changes — add the concept behind it and a question you'd expect to be
asked about it.

## Concepts to study

### Problem framing
- **Authorship attribution / stylometry**: identifying the author (here, the generating LLM) of
  a text from writing style rather than content. Classic stylometry (e.g. the Federalist Papers
  dispute, PAN competitions on author identification) is the right lens — this is *not* AI-vs-human
  detection, it's AI-vs-AI.
- Why style, not topic, should drive the model: `test.csv` has no `prompt_id`/topic info, and
  prompts likely differ between train and the hidden test set, so features tied to subject matter
  won't generalize — features tied to *how* a model writes should.

### Metric
- **Balanced accuracy**: mean of per-class recall (TP / (TP+FN) averaged over classes), vs plain
  accuracy which weights by class frequency. Know the formula and why it matters when classes are
  imbalanced (it isn't very imbalanced here, 150/class, but still used — probably because hidden
  test balance is unknown, or to keep rare/hard classes from being ignored).
- Be ready to explain: confusion matrix → per-class recall → mean. Also know plain accuracy and
  macro-F1 as alternatives, and why balanced accuracy differs from macro-F1 (recall only, vs
  harmonic mean of precision & recall).

### Validation strategy
- **GroupKFold** by `prompt_id`: why a naive random K-fold would leak — know how to explain data
  leakage in general and this specific instance (same prompt's 18 responses split across folds →
  content words become a shortcut that won't hold at test time).
- Stratification: with 18 classes you also want folds to preserve class balance (can combine
  `StratifiedGroupKFold` conceptually, or just check fold balance manually).

### Baseline features (classical, explainable — good first approach + good viva material)
- **TF-IDF** (word n-grams and/or **character n-grams**). Character n-grams (e.g. 2–5 grams)
  are a stylometry staple — they capture punctuation habits, suffixes, spacing, spelling
  patterns that word-level TF-IDF misses, and tend to beat word n-grams for authorship tasks.
- **Stylometric hand features**: average sentence length, sentence length variance, word length
  distribution, type-token ratio (vocabulary richness), punctuation frequency (em-dashes,
  semicolons, parentheticals), function-word frequency (the/of/and/but — a classic stylometry
  signal because function words are topic-independent), capitalization patterns, Flesch readability
  score, use of lists/colons, hedging phrases ("however", "moreover").
- Why these specific models' known tics matter: e.g. GPT-family's "it's not just X, it's Y" /
  em-dash habits, Claude's qualifying clauses, Gemini's structure — but these are *reportable
  observations from your own EDA*, not something to hardcode; the model should learn them.

### Classifiers to compare
- **Logistic Regression** (multinomial) on TF-IDF — strong, fast, interpretable baseline for
  text classification; know why it's a sane default (linear decision boundary over sparse
  high-dim features works well when features ≈ independent and plentiful).
- **Linear SVM** (`LinearSVC`) — often matches/beats logistic regression on text; know the
  margin-maximization intuition vs LR's probabilistic framing.
- **Naive Bayes** (Multinomial) — classic text-classification baseline, assumes feature
  (word) independence; fast sanity-check bound.
- **Tree ensembles** (Random Forest / Gradient Boosting) on hand-crafted stylometric features —
  usually weaker than linear models on raw TF-IDF but a reasonable complement to combine with text
  features.
- **Embeddings + classifier**: sentence embeddings (e.g. a pretrained sentence-transformer) fed
  into logistic regression / SVM / small MLP — captures semantics beyond bag-of-words; worth
  trying once the TF-IDF baseline is in.
- **Fine-tuned transformer classifier** (e.g. a small BERT/DeBERTa) — likely the ceiling
  approach if compute allows; know the tradeoff (higher accuracy ceiling, more compute, less
  interpretable, risk of overfitting on only ~2700 training rows without careful regularization).

### Why this is hard specifically for *this* data
- 150 train rows per class is small for 18 classes — watch overfitting, especially with
  high-dimensional TF-IDF (regularization strength `C` matters a lot).
- Sibling-model confusion: versions within the same family (e.g. `gpt-5.6-luna` vs
  `gpt-5.6-sol` vs `gpt-5.6-terra`, or `claude-opus-4-6` vs `claude-opus-4-8` vs `claude-opus-5`)
  are likely to be stylistically closest and hardest to separate — expect these to dominate the
  confusion matrix and the error analysis section of the report.
- Text length varies a lot (230–1900 chars) — short texts carry less stylistic signal; consider
  whether length itself should be a feature (and whether that's "fair" vs a shortcut).

### Error analysis concepts
- Confusion matrix read at the *family* level (group the 18 into GPT/Claude/Gemini/other) vs the
  full 18x18 — expect most of the matrix mass off-diagonal within families.
- Per-class recall/precision table — which classes are easiest (likely the singletons: Qwen,
  GLM non-flash, Kimi — less sibling competition) vs hardest (the 3-way or 5-way sibling groups).

## Q&A to be ready for

**Q: Why is this not just "detect AI-generated text"?**
A: Every example is AI-generated already; the task is multi-class — *which* AI, out of 18 named
models — so detectors built for human-vs-AI (e.g. perplexity-under-GPT-2) don't directly apply;
the signal needed is inter-model stylistic variation, not AI-ness.

**Q: Why balanced accuracy instead of plain accuracy?**
A: They coincide when classes are balanced, which train roughly is, but balanced accuracy is
robust to any class-frequency skew in the hidden test set and keeps the score from being
dominated by a few easy, high-frequency classes.

**Q: How did you validate, and why not a simple random train/test split?**
A: GroupKFold on `prompt_id`, because each prompt is answered by ~18 models — a random split
leaks the same topic across train/val, letting the model shortcut on content words instead of
learning style; the real test set has unseen prompts (no `prompt_id` column at all in test.csv),
so the validation split should mimic that.

**Q: What's your biggest source of error and why?**
A: Confirmed empirically in attempt 01 (CV balanced accuracy 0.329, 18-class, GroupKFold):
almost all confusion is *within-family, between sibling versions* — `gemini-3.7-flash` vs
`gemini-3.8-flash` confuse each other at a 0.27-0.31 rate, the three `gpt-5.6-*` variants
confuse each other, `glm-5.3` vs `glm-5.3-flash`, `claude-sonnet-5` vs `claude-opus-4-6`.
Models with no close sibling in the label set score far better on their own:
`gemini-3.1-pro-preview` gets 0.70 recall, `gpt-6-astra` 0.59, `claude-opus-5` 0.51. This says
family-level style (vocabulary, structure, punctuation habits broadly) is learnable from ~2700
rows; the fine-grained difference between two versions of the same underlying model is a much
subtler signal that a bag-of-n-grams linear model mostly can't resolve with this little
per-class data (~120-150 training rows per class).

**Q: Why did a standard-scaled dense feature block tank your score, and why L2-normalize it
instead?**
A: TF-IDF rows are L2-normalized by default (row norm = 1 for the word block, 1 for the char
block). Standardizing the 58 stylometric features to unit variance each gives that block a row
norm of roughly sqrt(58) ≈ 7.6 — about 5-8x the scale of either TF-IDF block. For an L2-regularized
linear model, that imbalance means the optimizer effectively fits a much stronger regularization
penalty on the TF-IDF coefficients relative to the stylo ones, so the ~60,000 TF-IDF dimensions
(the stronger signal) get crowded out by 58 weaker hand-crafted features. Row-L2-normalizing the
stylo block to the same per-row scale as the other two blocks puts all three "views" on equal
footing before the regularizer sees them — a standard move whenever concatenating heterogeneous
feature blocks (sparse+dense, different natural scales) for a linear model.

**Q: Why TF-IDF character n-grams over word n-grams (or vice versa)?**
A: Character n-grams capture sub-word stylistic tics (punctuation, spacing, morphology) that are
less topic-dependent than whole words — good fit for a style-attribution task where topic should
not be the signal. (Confirm empirically in `approaches/`, don't just assert this.)

**Q: Is this a "code competition"? What does that imply?**
A: `test.csv` ships with only 3 rows, strongly suggesting the real test set is hidden and scored
by rerunning a submitted notebook on Kaggle's infrastructure, not by uploading a CSV built
locally — must confirm on the Rules tab before the deadline, since it changes submission
mechanics entirely (notebook must run end-to-end within Kaggle's environment/time limits).

**Q: What would you try next with more time/compute?**
A: Fine-tuned transformer encoder classifier; ensembling TF-IDF-linear with embeddings-based
and/or stylometric-feature models; targeted features for the hardest sibling pairs found in
error analysis.

**Q: Did your cross-validation score reliably predict your real leaderboard score?**
A: Mostly, but with one major exception we found and can explain. Attempt 01's CV (0.3289) and
real LB (0.341) agreed closely — CV was trustworthy there. But attempt 05 (TF-IDF+stylo+MiniLM
embeddings + a prompt-group Hungarian-assignment layer) scored CV 0.4275, yet its real LB score
was only 0.317 — *lower* than attempt 01, the opposite of what CV predicted. We isolated the
cause with attempt 06 (identical pipeline, grouping forced off): real LB recovered to 0.327,
confirming the grouping/assignment layer was the main source of the CV/LB gap. The reason: that
layer assumes the hidden test set is laid out in clean, complete 18-row prompt-groups — an
assumption our own GroupKFold folds satisfy by construction (since they're carved from
`train.csv`, which really does have exactly 18 responses per prompt), but that CV has no way to
actually test against the *hidden* test set's real structure. A technique can look validated by
CV while still depending on an assumption CV can't probe — this is a textbook case of a
CV/leaderboard divergence caused by an unverifiable structural assumption, not ordinary variance,
and it's the single most important empirical finding in the whole project for the report's error
analysis / discussion section.

**Q: After that finding, is adding pretrained embeddings worth it?**
A: Less clearly than it first looked. With grouping removed, attempt 06 (embeddings, no grouping)
scored LB 0.327, still below attempt 01 (no embeddings, no grouping) at LB 0.341 — even though its
own CV (0.3393 ungrouped) was slightly higher than attempt 01's (0.3289). `all-MiniLM-L6-v2` is a
general-purpose *semantic similarity* embedding model, not one trained for authorship/style
attribution, so on prompts unseen between train and the hidden test set, some of what it
contributes in CV may be topic-ish signal that doesn't generalize as well as the explicitly
style-oriented character n-gram and stylometric features do. Lesson: a small CV improvement from
adding a feature source is not strong evidence it will help on the real leaderboard — each
meaningful pipeline change should ideally be confirmed by an actual submission, not just CV,
especially when daily submissions are scarce.
