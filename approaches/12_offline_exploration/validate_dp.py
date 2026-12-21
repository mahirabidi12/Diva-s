"""Final distinct-author DP over recovered prompt groups: offline validation.

For each simulation: keep a random 2..18 passages per prompt (uneven class rates), recover
groups from the kept texts only (the pipeline's TF-IDF grouping), then for each held-out fold
pick (alpha, temp, thr) on the other four folds and score the held-out fold.
"""
import itertools, json, sys
from harness import *

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TEMPS = [1.0, 1.5]
THRS = [0.10, 0.15, 0.25]


def run(mask, seed):
    idx = np.flatnonzero(mask)
    res = {}
    cache = {}
    for thr in THRS:
        gr = recover_groups(train.text.values[idx], thr)
        for t in TEMPS:
            cache[(thr, t)] = (gr, dp_scores(LP[idx], gr, t))
    folds = F[idx]; y = Y[idx]
    picks, scored = [], []
    pred_cv = np.empty(len(idx), int)
    for f in range(5):
        tr, te = folds != f, folds == f
        best = max(((ba(y[tr], ((1 - a) * LP[idx][tr] + a * cache[(thr, t)][1][tr]).argmax(1)), a, t, thr)
                    for a in ALPHAS for t in TEMPS for thr in THRS))
        _, a, t, thr = best
        picks.append((a, t, thr))
        pred_cv[te] = ((1 - a) * LP[idx][te] + a * cache[(thr, t)][1][te]).argmax(1)
    return dict(n=len(idx), base=ba(y, LP[idx].argmax(1)), dp_cv=ba(y, pred_cv), picks=picks)


if __name__ == '__main__':
    out = []
    masks = [np.ones(len(Y), bool)] + partial_masks(100, 5)
    for i, m in enumerate(masks):
        r = run(m, i); out.append(r)
        print(i, r['n'], 'base %.4f  dp(cv) %.4f  delta %+.4f' % (r['base'], r['dp_cv'], r['dp_cv'] - r['base']), r['picks'], flush=True)
    json.dump(out, open('results_dp.json', 'w'), indent=1)
