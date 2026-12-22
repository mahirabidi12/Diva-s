# Attempt 13 — re-fitted reader weights on the 0.757 notebook (prepared, not submitted)

## Research behind it (2026-12-22)
- Nobody above 0.8 on the LB has published a method. Public write-ups agree on the hidden test:
  ~4,000 passages, ~2,000 unseen prompts, **~2 passages per prompt** (~20% singletons). CV at
  k≈2 tracks the LB at r = 0.91; full 18-group CV only r = 0.13 (LatkoNazar, yauwes, Jun Matsui).
- The two largest reported levers: (1) data volume (pool pretraining, +0.14 for one encoder;
  days of GPU, not feasible now); (2) **fitting the blend weights honestly**, which the public
  0.757 line has never done for its six LoRA/encoder readers.
- PiKa919 (github.com/PiKa919/kaggle-name-that-llm, `findings.md` §15–16) scored the same
  members (q14v5, q8v5, ll8v5 v5 adapters, n14b, q25_14, deb, Gaussian heads) on 1,500 held-out
  Open Pool passages and fitted the weights with prompt-grouped CV:
  natural density (1.27 passages/prompt) 0.6106 → **0.6448**, dense 0.7286 → **0.7567**.
  Member ranking was identical on both eval sets (ll8v5 strongest, n14b/q25_14/deb weakest).
  Their submission of it ran out of RAM for an unrelated reason, so **no LB confirmation exists**.

## Variants (only the `w` / `gauss` scalars change; everything else = attempt 10, 0.757)
| member | attempt 10 | 13a fitted | 13b half-step |
|---|---:|---:|---:|
| q14v5 | 3.0 | 3.668 | 3.317 |
| q14v5 gauss | 0.70 | 0.914 | 0.800 |
| q8v5 | 2.0 | 1.863 | 1.930 |
| q8v5 gauss | 0.44 | 0.599 | 0.513 |
| ll8v5 | 1.0 | 3.602 | 1.898 |
| n14b_clean | 2.5 | 0.332 | 0.911 |
| q25_14 | 1.0 | 0.246 | 0.496 |
| deb | 1.0 | 0.344 | 0.587 |
| r27 (27B) | 2.2 | 2.2 | 2.2 |

Both carry the attempt-11b time guard. Runtime is unchanged (weights only scale outputs).

## Expected effect, honestly
The +0.03 was measured on a reader-only blend at ~0.61–0.64 BA. In our notebook these readers
are one input to later stages (27B reader at 2.2, native share 0.40, GLM/Kimi/ATLAS, Flash gate),
which already fix part of the same errors, so the gain should be diluted: plausible range
−0.005 to +0.015 on the LB. Our `n14b_clean` also blends a second adapter that PiKa919's n14b
did not have, so its fitted weight is the least certain number. Use 13a for the full test of the
hypothesis; 13b is the hedge if the pool eval set overstates the shift.

Build: `python build_notebooks.py <matterhorn V1 .ipynb> .`
