# Attempt 09: reproduction of kozykappa's public 0.755 notebook (credited)

- **Source:** https://www.kaggle.com/code/kozykappa/lb-0-755-ntl-kimi-probe-calibration-qwen-27b (Kydyrbek Kozykorpesh),
  built on Paysis, lightningv08, nischaydnk, tbn12321 and others. Not our work; run unmodified on Sanaa's account
  via Copy & Edit.
- **Why this version:** compared with the 0.754 notebook of attempt 08, it lowers the Kimi-K3 probe weight
  (0.10 → 0.08) and adds per-stage time-limit guards, so each stage stops before Kaggle's 9 h limit instead of
  risking a timeout.
- **Public LB: 0.755** (21 Dec 2026). This is our reference ceiling, not our model.
- `kernel-metadata.json` lists the 40 attached inputs (19 datasets, 20 models, 1 notebook output).
