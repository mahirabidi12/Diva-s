"""Offline validation on tbn12321/ntl-stack-oof (5 prompt-grouped folds).

Every tunable is chosen on the 4 training folds and scored on the held-out fold.
Partial-group simulation: for each prompt keep a random 2..18 of its passages, with
per-class keep rates that also vary, so class counts are uneven like the hidden test.
"""
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

import os
ROOT = os.environ.get('NTL_ROOT', '../../')  # folder holding data/train.csv and oof/stack_oof.npz
train = pd.read_csv(ROOT + 'data/train.csv')
z = np.load(ROOT + 'oof/stack_oof.npz')
assert (z['ids'] == train.id.values).all()
LABELS = list(z['labels'])
LP = z['lp'].astype(np.float64)
Y = z['y']; F = z['folds']
G = pd.factorize(train.prompt_id)[0]
assert (np.array(LABELS)[Y] == train.model.values).all()


def ba(y, p, n=18):
    r = [np.mean(p[y == c] == c) for c in range(n) if np.any(y == c)]
    return float(np.mean(r))


def partial_masks(seed, n_sims=1):
    """Boolean masks keeping a random 2..18 passages of each prompt, uneven per class."""
    out = []
    for s in range(n_sims):
        rng = np.random.default_rng(seed + s)
        rate = rng.uniform(0.35, 1.0, 18)          # uneven class presence
        keep = np.zeros(len(Y), bool)
        for g in np.unique(G):
            rows = np.flatnonzero(G == g)
            k = rng.integers(2, len(rows) + 1)
            w = rate[Y[rows]]; w = w / w.sum()
            keep[rng.choice(rows, size=k, replace=False, p=w)] = True
        out.append(keep)
    return out


def assign(scores, groups):
    """At most one passage per author within each group (Hungarian on log-scores)."""
    pred = scores.argmax(1).copy()
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        if len(rows) < 2 or len(rows) > 18:
            continue
        r, c = linear_sum_assignment(-scores[rows])
        pred[rows[r]] = c
    return pred


def recover_groups(texts, thr=0.15):
    """The pipeline's lexical grouping (infer.py): TF-IDF content words + capped average link."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from prompt_groups import capped_agglo
    v = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05)
    X = v.fit_transform(texts)
    return capped_agglo((X @ X.T).toarray(), 18, thr)


def dp_scores(lp, groups, temp=1.0):
    """log of the exact distinct-author marginals per inferred group (rows outside 2..18 unchanged)."""
    from prompt_dp import distinct_marginals
    out = lp.copy()
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        if 2 <= len(rows) <= 18:
            out[rows] = np.log(np.maximum(distinct_marginals(lp[rows] / temp), 1e-300))
    return out
