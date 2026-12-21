# Attempt 12 — offline exploration of new levers (Chhavi, 2026-12-22)

All numbers are balanced accuracy (BA) on `tbn12321/ntl-stack-oof` (5 prompt-grouped folds,
OOF log-probs of a stack scoring 0.758 on the public LB; OOF BA 0.7969). Every weight or threshold
was chosen on 4 folds and scored on the 5th. **Nothing here was submitted**: no idea cleared
the bar (a consistent gain larger than the ±0.002 LB noise under realistic test structure).

Setup: put `train.csv` in `$NTL_ROOT/data/`, `stack_oof.npz` in `$NTL_ROOT/oof/`, and (for the
pool experiments) a filtered Open Pool parquet at `$NTL_POOL` (rows not flagged
`flag_near_train_prompt` / `flag_train_prompt_regen`, 40–250 words).

| # | Idea | Script | Offline result (fold-honest) | Verdict |
|---|---|---|---|---|
| 12a | Final distinct-author DP over recovered prompt groups, 2–18 passages per prompt | `validate_dp.py` | +0.056 to +0.074 (full groups +0.122) | Misleading: test is not structured like this |
| 12b | Same, **realistic test**: 1–8 passages per prompt (mean ≈2.3), uneven class rates, ~3,700 Open Pool distractor passages so grouping faces test-like density | `validate_dp_realistic.py` | best mean +0.006 (thr 0.25, α 0.5–0.75), worst draw −0.002 to −0.003; aggressive settings −0.02 | Small; the pipeline already does part of this (Gaussian-head DP, Flash gate, peer step). Kept as a candidate only |
| 12c | Per-class log-prob offsets tuned for BA | `validate_offsets.py` | −0.016 to +0.004 across draws (−0.007 on full train) | **Rejected** |
| 12d | Sibling specialists trained only on Open Pool (word+char TF-IDF + logistic), added inside the group | `validate_specialists.py` | GPT-5.6 trio −0.0004, GLM pair +0.0000, Gemini Flash −0.0007, **Claude +0.0015** | Rejected except Claude (too small to submit alone) |
| 12e | Test-time self-training (pseudo-labels on confident rows → TF-IDF model → uncertain rows), prompt-honest cross-fitting | `validate_selftrain.py` | −0.003 to 0.000 | **Rejected** |

## What we learned
- The 0.758 stack makes **no use of prompt groups**: a hard one-author-per-prompt assignment with
  the true groups lifts its OOF BA from 0.797 to 0.936. That looks like the road to gold, but it
  isn't. Public write-ups estimate ~2 passages per test prompt, and our realistic simulation
  agrees: under that structure the gain shrinks to under +0.01, and forcing the constraint
  becomes harmful. This is also why Mahir's attempt 05 dropped on the LB.
- Open Pool TF-IDF specialists are far weaker than the stack inside each sibling group (GPT-5.6:
  0.58 vs 0.81 within-group accuracy; GLM 0.54 vs 0.98), so they add almost nothing. Beating the
  readers on siblings needs a stronger model trained on the pool, not a bag of n-grams.
- Per-class offsets and self-training overfit the folds.

## Caveats
- The stack OOF is not our pipeline, and only its combiner is out-of-fold (its README says LB is
  about 0.04 lower). It is used to rank ideas, not to predict LB.
- Distractor scores in 12b are borrowed from train rows with the same label, so the simulation
  keeps the stack's confusion profile but not its behaviour on pool text.
- Test structure (passages per prompt) is a community estimate, not official.
