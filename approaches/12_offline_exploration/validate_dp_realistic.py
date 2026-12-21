"""Realistic stress test for a final distinct-author step.

Hidden test (community estimates): ~4,000 passages, ~2,000 unseen prompts, 1-8 passages per
prompt, uneven model counts. Simulation per draw:
  * eval rows: for each of the 150 train prompts keep k ~ 1..8 passages (skewed to small k,
    mean ~2), with uneven per-class keep rates;
  * distractors: Open Pool passages (prompts not near train) drawn the same way until the set
    holds ~4,000 passages, so the grouping meets test-like density and topic overlap;
  * distractor scores: the stack OOF row of a random train passage with the same true label
    (keeps the stack's confusion profile), never one of the eval rows;
  * groups recovered from all ~4,000 texts with the pipeline's TF-IDF grouping;
  * score = BA on the eval rows only, for (1-a)*LP + a*DP.
"""
import json, os, sys
from harness import *

pool = pd.read_parquet(os.environ.get('NTL_POOL', 'pool_clean.parquet'))
size = pool.groupby('prompt_canon').prompt_canon.transform('size')
pool = pool[size <= 30].reset_index(drop=True)
L2I = {l: i for i, l in enumerate(LABELS)}
pool['y'] = pool.model.map(L2I)
pgroups = pool.groupby('prompt_canon').indices
pkeys = list(pgroups)
KS = np.arange(1, 9); KP = np.array([.42, .25, .12, .07, .05, .04, .03, .02])  # mean ~2.3


def draw(seed, total=4000):
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.3, 1.0, 18)
    ev = []
    for g in np.unique(G):
        rows = np.flatnonzero(G == g)
        k = min(rng.choice(KS, p=KP), len(rows))
        w = rate[Y[rows]]; w /= w.sum()
        ev += list(rng.choice(rows, k, replace=False, p=w))
    ev = np.array(ev)
    dis = []
    for key in rng.permutation(pkeys):
        if len(ev) + len(dis) >= total: break
        rows = pgroups[key]
        k = min(rng.choice(KS, p=KP), len(rows))
        dis += list(rng.choice(rows, k, replace=False))
    dis = np.array(dis)
    # distractor scores borrowed from train rows with the same label, outside the eval set
    free = np.setdiff1d(np.arange(len(Y)), ev)
    by = {c: free[Y[free] == c] for c in range(18)}
    lp_d = np.stack([LP[rng.choice(by[c])] for c in pool.y.values[dis]])
    texts = np.r_[train.text.values[ev], pool.text.values[dis]]
    lp = np.r_[LP[ev], lp_d]
    return ev, texts, lp


if __name__ == '__main__':
    n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ALPHAS = [0, .1, .2, .35, .5, .75, 1.0]
    rows = []
    for s in range(n_draws):
        ev, texts, lp = draw(1000 + s)
        n = len(ev)
        for thr in [0.10, 0.15, 0.25, 0.35]:
            gr = recover_groups(texts, thr)
            # purity of the eval rows' groups: share of grouped eval rows whose group mates all share its prompt
            from collections import Counter
            dp = dp_scores(lp, gr, 1.0)
            for a in ALPHAS:
                pred = ((1 - a) * lp[:n] + a * dp[:n]).argmax(1)
                rows.append(dict(draw=s, thr=thr, a=a, n=n, ba=ba(Y[ev], pred), base=ba(Y[ev], lp[:n].argmax(1))))
        print('draw', s, 'eval rows', n, flush=True)
    R = pd.DataFrame(rows); R['delta'] = R.ba - R.base
    R.to_csv('results_dp_realistic.csv', index=False)
    print(R.groupby(['thr', 'a']).delta.agg(['mean', 'std', 'min']).round(4).unstack(0))
