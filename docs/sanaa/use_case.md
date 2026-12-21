# Use Case — Decision (2026-11-26)

## Chosen: dataset-level provenance auditing
**Question answered:** "Was this collection of synthetic text really produced by the model it claims, and if not, how much came from elsewhere?"
This replaces "which model wrote this one paragraph?", which is too unreliable at about 0.32–0.45 balanced accuracy per passage.

### Evidence from our baseline (prompt-grouped out-of-fold predictions, TF-IDF + logistic regression, n=500 per simulated dataset, 300 trials)
Mixture estimated with EM prior adjustment (Saerens et al., 2002) on the classifier's probabilities.
| Scenario | Estimate |
|---|---|
| Clean "gpt-5.5" dataset (control) | non-OpenAI share 0.006 ± 0.017 → few false alarms |
| 5% secretly claude-opus-5 | 0.030 ± 0.039 → **below the detection limit** |
| 15% secretly claude-opus-5 | **0.146 ± 0.050** → detected and roughly right |
| Random 6-provider mixtures | total-variation error 0.20 (classify-and-count: 0.48) |
| Random 18-model mixtures | total-variation error ~0.37–0.40 → **not usable yet** |

**Project metric for the use case:** *minimum detectable contamination fraction*. Lowering it, by improving the classifier, is the applied payoff of the research.

### Motivation and citations
- Corpus-level estimation precedent: Liang et al., ICML 2024: 10.6% of ICLR 2024 review sentences were substantially LLM-modified (https://arxiv.org/abs/2403.07183)
- Provider fingerprints exist (97%, 5 providers): Sun et al., ICML 2025 (https://arxiv.org/abs/2502.12150)
- Distillation via other labs' outputs: Anthropic reports, Feb and Sep 2026 (https://www.cnbc.com/2026/02/24/anthropic-openai-china-firms-distillation-deepseek.html, https://thehackernews.com/2026/09/anthropic-says-seven-china-based-ai.html)
- Watermarks don't cover this: SynthID is most reliable on Google's own models and weakens under paraphrase. EU AI Act Art. 50 machine-readable marking has applied since 2 Aug 2026 (legacy systems by 2 Dec 2026), but only to compliant providers.
- Text-only substitution detection is hard: Cai et al., NeurIPS 2025 (https://arxiv.org/abs/2504.04715)

## Considered and rejected as the headline
- Per-passage forensic attribution (compliance, academic integrity): accuracy too low to act on single documents.
- Benchmark contamination: attribution ≠ training exposure.
- Influence-operation attribution: sensitive, and short social-media posts are a different domain.
- Model lineage testing: existing methods (NeurIPS 2025) need query access to the models; ours is text-only, so cite it only as related work.
