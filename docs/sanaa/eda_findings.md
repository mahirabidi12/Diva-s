# Name That LLM — Data Facts & First Baseline (2026-11-26)

Source: Kaggle API download (`data/`). Baseline numbers come from our own 5-fold cross-validation (CV), not from the leaderboard.

## Files
- `train.csv`: 2,699 rows · columns `id, prompt_id, text, model`
- `test.csv`: **3 rows only (placeholder)**. Columns `id, text`, **no `prompt_id`**. The real ~4k test set is hidden and only exists when the notebook runs on Kaggle (code competition).
- `sample_submission.parquet`: columns `id, model` (string labels)

## Structure
- 150 prompts × 18 models. 149 prompts have all 18 models; 1 prompt has 17 (claude-fable-5 is missing once).
- **Exactly one passage per (prompt, model)** in train. Assume the same holds in test, but it is unconfirmed; check the Data tab text.
- Classes are balanced (150 each, fable 149). Passages are 36–274 words (median 101). No duplicate texts.
- Topics: creative prose, mathematics, physics, biology, philosophy, computer science (e.g., Voyager record, golden ratio, Gödel, haiku).
- Plain prose: **no newlines, markdown, bullets or headings**. Formatting has been removed, so style signals must come from wording and punctuation.

## 18 labels (6 providers)
- **Anthropic (5):** claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5
- **Google (4):** gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash
- **OpenAI (5):** gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra
- **ZAI (2):** glm-5.3, glm-5.3-flash
- **Moonshot (1):** kimi-k3
- **Qwen (1):** qwen3.8-max

## Punctuation fingerprints (% of passages containing each mark)
| Group | em dash — | curly apostrophe ’ | curly quotes “” |
|---|---|---|---|
| Claude (all 5) | 63–83 | 0 | 0 |
| GLM (both) | 79–82 | 0 | 0 |
| Gemini (all 4) | ~0 | 6–31 | ~0 |
| GPT (all 5) | 9–37 | 42–53 | 7–15 |
| Kimi | 52 | 32 | 9 |
| Qwen | 3 | 29 | 1 |

Punctuation alone separates the providers well. Within a provider, these marks don't distinguish models.

## Baseline: char 1–5 + word 1–2 TF-IDF → logistic regression (balanced)
| Validation | Balanced accuracy |
|---|---|
| Random stratified 5-fold | **0.103** |
| Grouped by prompt (GroupKFold) | **0.320** |
| Grouped + Hungarian assignment using true prompt groups (upper bound) | **0.418** |
| Provider-level accuracy (grouped) | 0.672 |

- **Random split is worse than grouped split.** If a test passage's 17 sibling answers to the same prompt are in train, topic words pull the prediction toward the *wrong* models. This shows topic is the main confounder, and it's a strong point for the proposal.
- The **one-model-per-prompt** constraint is worth about +10 points, even with an oracle grouping. In test we must recover the prompt groups ourselves, because there is no `prompt_id`.

## Hardest confusions (grouped CV)
1. gemini-3.8-flash ↔ gemini-3.7-flash ↔ gemini-3.6-flash (most confusion; successive Flash versions)
2. gpt-5.6-sol ↔ luna ↔ terra (sibling variants)
3. glm-5.3-flash → glm-5.3
4. **glm-5.3 → claude-opus-5 (31 cases, across providers).** Is this shared style or distillation? Worth a research question.

Per-model recall ranges from 0.11 (claude-fable-5) to 0.70 (gemini-3.1-pro-preview).

## Open items to read from the pasted pages
- Is external data allowed (e.g., generating extra passages from the same models)?
- Test size and whether it has the same 18-per-prompt structure
- Notebook limits (GPU, runtime, internet off), team size, final deadline
- Prize amount (search results disagree: $50k vs $75k)
