# Capstone plan: from the 0.758 public line toward 0.78+ (owner: Sanaa, branch `sanaa`)

**Status (22 Dec 2026):** this is the long-run track for the capstone. It will NOT be finished by the assignment
deadline. The assignment submission is attempt 13 (reproduction of the public 0.758 line). Everything below is
scoped for the weeks up to the competition close (13 Jan 2027) and the course demo/report.

## 1. What we know for certain (from our own runs and public measurements)

| Fact | Evidence |
|---|---|
| The hidden test has about **2 passages per prompt**, not 18. Validation only tracks the LB (r≈0.91) when it replays that sparse regime. | LatkoNazar/Name-That-LLM write-up; our v3 result (0.737 vs 0.757 for the same base without our reader) |
| Our prompt-centred reader helps only when groups have ≥4 passages. Under k≈2 it is neutral to harmful as a tie-breaker (-0.005 to -0.010). | `experiments/sanaa/src/k2_regime.py` |
| Mixing a small model into the first stage hurts; the public precedent that worked used small models **only as final sibling tie-breakers**. | Kaggle discussion (0.584→0.608 alone, 0.721–0.728 mixed, 0.730 as tie-breaker) |
| 73% of the frontier's errors are within-family. Hard pairs: gemini-3.7 vs 3.8 (recall 0.51), gpt-5.6 sol/luna/terra, glm-5.3 vs flash (≈chance pairwise), claude-fable-5. Short passages are hardest. | emanuelemiranda per-class OOF map (11 public OOF files) |
| Every public gain since 0.744 is a post-hoc fix on one pipeline: cross-family ATLAS (+0.011), Kimi probe weight, Flash gate (+0.001–0.002). Public frontier: 0.758. Gold line: ≈0.796. | alexchilton "What moved the board"; leaderboard 22 Dec |
| Teams at 0.80+ have their own trained readers; nobody has reached gold by tweaking the public stack. | Leaderboard gap vs public notebooks |

## 2. Principle for everything that follows

**No change is submitted unless it wins in a k≈2 replay of the full inference path, nested, on our own OOF.**
We can only measure this for components we train ourselves (we have no OOF of the public pipeline's final output;
that is why v3's offline gain did not transfer).

## 3. Phases

### Phase 0 (22–24 Dec): lock silver, record the truth
- Attempt 13: 0.758 line reproduction (assignment submission).
- HISTORY: v3 result, diagnosis, the k≈2 finding. Done on this branch.

### Phase 1 (weeks of 29 Dec): a validation harness that predicts the LB
- Build `k2_harness`: given any set of per-passage log-prob files on train (5 prompt-grouped folds), replay the test
  regime: sample 1–3 passages per prompt, recover groups the way the pipeline does (reciprocal TF-IDF pairs), run
  the post-hoc steps, score balanced accuracy. Report mean over 10 draws.
- Calibrate it: run the harness on the public member OOFs we already have (L24 readers, native expert) and on
  tbn's stack, check the ordering matches known LB scores (0.60–0.63 readers, 0.68 native, 0.758 stack).
- Deliverable: one script, one table. Anyone on the team can test an idea in minutes without a submission.

### Phase 2 (weeks of 29 Dec and 5 Jan): our own readers, trained on the Open Pool
- Data: `crtproduction/name-that-llm-open-pool` (478k weighted passages, CC BY-SA) + `olegzholobov` corpus, normalised
  to competition style (markdown stripped, 40–250 words), class-balanced, prompt-grouped folds; train.csv held out
  entirely for validation.
- Reader A: Qwen3-8B-Base + LoRA, mid/late-layer mean-pool head, 18-way, trained on the pool; 5 fold adapters.
  (This is how the public L24 readers were made; they score 0.60–0.63 alone and carry most of the stack's weight.)
- Sibling specialists B: pairwise rankers on **same-prompt pairs** from the pool, one per hard group:
  gemini 3.6/3.7/3.8, gpt-5.6 sol/luna/terra, glm-5.3 vs flash, claude opus-4-6/4-8/5/sonnet-5/fable-5.
  Features: reader A hidden states of the pair difference + the Flash-gate style views. This is the recipe with a
  public track record (the Flash gate), extended to the other families.
- Compute: Kaggle gives 30 GPU-hours/week/account; 4 accounts = 120 h/week. Reader A ≈ 10–15 h per fold set on
  2×T4 at 4-bit; specialists are cheap.
- Validation: Phase-1 harness, k≈2, nested. Keep only components with Δ ≥ +0.003 over the stack proxy.

### Phase 3 (week of 5 Jan): integration and submissions
- Add the specialists as **late-stage gated tie-breakers** on the 0.758 line (never into the first-stage blend).
- Submit at most one change at a time, with the harness number written in the description; ≥ 2 submissions kept
  for the final selection (best LB + most principled).
- Final selection by 13 Jan.

### Phase 4 (course): Whodunit deliverables
- Dataset-provenance audit layer (EM mixture estimate) on top of the final classifier, the Streamlit app, user test,
  6-page report with the honest negative results (v3, external data for n-grams) and the k≈2 lesson.

## 4. Honest expectations
- Phase 1 alone: no LB change, but it stops us wasting submissions.
- Phase 2+3: specialists comparable to the Flash gate give +0.001–0.003 each; a reader A at least as strong as the
  public L24 readers, used correctly, could give +0.005–0.015. **0.76–0.77 is a realistic target; 0.796 (gold) needs
  reader quality we have not yet demonstrated.** We will know by the end of Phase 2 whether gold is in reach.

## 5. Where things live
- Scripts: `experiments/sanaa/src/` (`k2_regime.py`, `tiebreak_exp.py`, `diagnose_v3.py`, blend and reader scripts)
- Attempts: `approaches/12_whodunit_v3_reader_blend/` (0.737, negative result), `approaches/13_0758_line_reproduction/`
- Log: `docs/HISTORY.md` (rows 12–13 and the 22 Dec entry)
