"""Optional sibling comparison on the same two likelihoods already read by ATLAS."""
import numpy as np
import atlas_rules as rules

REDUCE_CLAUDE = False
JOINT_FAMILIES = ['gemini', 'claude']
METHOD = 'paired'


def features(n, scores):
    a, b = scores.T
    return np.column_stack(((b - a) * np.sqrt(n), (a + b) / 2, np.log(n)))


def fit_contrast(train, ll, truth, lengths, left, right, method):
    x = features(lengths, ll[:, [left, right]])
    a, b = np.flatnonzero(truth == left), np.flatnonzero(truth == right)
    if method == "paired":
        prompts = train.prompt_id.to_numpy()
        _, i, j = np.intersect1d(prompts[a], prompts[b], return_indices=True)
        first, second = x[a[i]], x[b[j]]
    elif method == "robust":
        lower, upper = np.quantile(x[np.r_[a, b]], [0.025, 0.975], axis=0)
        first = np.clip(x[a], lower, upper)
        second = np.clip(x[b], lower, upper)
    else:
        raise ValueError("Invalid calibration method")
    if min(len(first), len(second)) < 80:
        raise ValueError("Insufficient calibration data")
    center = (first.mean(0) + second.mean(0)) / 2
    cov = (np.cov(first.T) + np.cov(second.T)) / 2
    if method == "paired":
        # Half the variance of a matched difference estimates within-prompt noise.
        cov = 0.5 * cov + 0.25 * np.cov((first - second).T)
    shrunk = 0.55 * cov + 0.45 * np.diag(cov.diagonal())
    slope = np.linalg.solve(shrunk, second.mean(0) - first.mean(0))
    return center, slope


def choose(train, ll, truth, lengths, labels, pairs, gaps, sizes, values, votes):
    margin = gaps - rules.WEIGHT * votes
    choice = margin < 0
    close = np.abs(margin) <= 0.35
    for a, b in np.unique(pairs[close], axis=0):
        family = labels[a].split("-", 1)[0]
        if family != labels[b].split("-", 1)[0]:
            continue
        use = close & (pairs[:, 0] == a) & (pairs[:, 1] == b)
        if family == "claude" and REDUCE_CLAUDE:
            choice[use] = 0.20 * votes[use] > gaps[use]
        elif family in JOINT_FAMILIES:
            center, slope = fit_contrast(train, ll, truth, lengths, a, b, METHOD)
            ratio = (features(sizes[use], values[use]) - center) @ slope
            if not np.isfinite(ratio).all():
                raise ValueError("Invalid calibrated contrast")
            choice[use] = rules.WEIGHT * np.clip(ratio, -rules.CLIP, rules.CLIP) > gaps[use]
    return choice
