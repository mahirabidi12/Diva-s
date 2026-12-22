# Attempt 12: Whodunit v3, public 0.756 line + Flash Gate + our topic-centred Qwen reader

**Kaggle notebook:** `sanaaara/whodunit-v3-reader-blend`, version 2. Submitted 22 Dec 2026, about 02:20 IST.
**Public LB: 0.737** (22 Dec 2026). Negative result: 0.020 below attempt 10 (same base without our reader). Diagnosis in `docs/HISTORY.md` (22 Dec entry) and `experiments/sanaa/src/k2_regime.py`.

## What is ours and what is not
- **Base (not ours, credited):** matterhorn3838 "Name THAT LLM V1", which is lightningv08's 0.756 pipeline
  (lineage: Paysis, kozykappa, wellkilo, lightningv08, nischaydnk, tbn12321 and others) plus evereschen's
  Flash Morphology Gate. It's the same base as attempt 10, so **attempt 12 − attempt 10 = the effect of our reader**.
- **Ours, two marked additions:**
  1. `reader_cell.py`, a new cell directly above the base-ensemble runner. It runs frozen Qwen3-0.6B + 1.7B base
     models on the test passages: mean-pooled hidden states from 7 layers, centred within recovered prompt groups
     (TF-IDF clustering at cosine distance 0.90), scored by a linear head we trained on train.csv
     (`export_reader.py`, scaler folded into the weights). The weights are attached as the private dataset
     `sanaaara/whodunit-reader-weights`.
  2. `infer_patch.py`, appended to the `%%writefile infer.py` cell after the native stage. Final distribution =
     `softmax(log P + 0.2 · log Q)`, the same form the native stage uses, behind an agreement gate (≥ 0.30).
     On any failure the base outputs are kept unchanged.

## Why
See `experiments/sanaa/README.md` §5. On the public stack's OOF (`tbn12321/ntl-stack-oof`), adding this reader
gave +0.013 BA with full groups and +0.009 to +0.019 under partial prompt groups. The uncentred version of the same
features adds 0.000.

## Checks done before submitting
- The reader cell ran in the Kaggle commit run: `Whodunit reader ready: 3 rows, 3 groups, 113s` (weights found, GPU OK).
- The pulled notebook was verified: the infer.py patch is present exactly once, infer.py parses, the reader cell
  sits directly above the runner, and the GPU / Qwen models / weights dataset are attached.
- The patch was unit-tested locally: argmax(final logits) == predictions (the runner asserts this), and a
  missing reader file leaves the outputs untouched.

## How it was built (Kaggle API limits we hit)
API pushes were rejected (403) for notebooks larger than about 1-2.5 MB and for GPU notebooks on this account, and
repeated pushes got rate-limited. So it was built in the browser: Copy & Edit the matterhorn notebook, add the 2 Qwen
models and the weights dataset, paste `infer_patch.py` at the end of the infer.py cell and `reader_cell.py` as a new
cell above the runner, set GPU T4 x2, then Save & Run All.
