# Name That LLM — Kaggle Competition

Project home for https://www.kaggle.com/competitions/name-that-llm

## Folder map

- `docs/COMPETITION_BRIEF.md` — everything extracted about the task, data, metric, rules, and assignment deadlines.
- `docs/HISTORY.md` — running log: what we tried, when, CV/LB scores, findings. Update after every session.
- `docs/VIVA_PREP.md` — concepts to study + Q&A for the viva on this submission.
- `approaches/` — one subfolder per modeling approach (e.g. `01_eda_baseline/`). Each has its own notes/notebook.
- `submission/` — the assignment deliverable (`REPORT.md`, `notebook.ipynb`, `kaggle.txt`) staged for zipping as `A1_<rollnumber>.zip`.
- `data_raw/` — downloaded competition files (`train.csv`, `test.csv`, `sample_submission.parquet`). Gitignored; redownload with the command below.

## Setup

```bash
cd /Users/mahirabidi/NameTheLLM
source .venv/bin/activate   # venv already created with kaggle + pandas + sklearn etc.
pip install -r requirements.txt   # if venv needs rebuilding
```

Kaggle credentials are already at `~/.kaggle/kaggle.json` (username: `abidimahir`).

```bash
kaggle competitions download -c name-that-llm -p data_raw
cd data_raw && unzip -o name-that-llm.zip
```

## One-line task summary

Given a short piece of text, predict which of 18 LLMs generated it (18-class classification). Scored by **Balanced Accuracy**. See `docs/COMPETITION_BRIEF.md` for full detail.
