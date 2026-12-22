# Why did v3 lose 0.02 on the LB? Rebuild an approximation of the pipeline's own stage-1 from its members' honest OOF
# and test our reader against THAT, not against tbn12321's stack.
import sys, numpy as np, pandas as pd
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import LABELS, recover_groups, assign, bacc
tr = pd.read_csv('data/train.csv'); y = np.searchsorted(LABELS, tr.model.values); g = tr.prompt_id.values
D = 'data/oof2/tbn12321_bk-kaushikkaush-ntl-honest-oof-l24-readers/'
def honest(name):
    z = np.load(D + f'oof_dump_{name}.npz'); assert list(z['labels']) == LABELS and (z['ids'] == tr.id.values).all()
    lp = z['lp']; out = np.zeros(lp.shape[1:])
    for p in np.unique(g):                                  # held-out fold = the adapter that fits this prompt worst
        m = g == p; k = np.argmin([lp[f][m, y[m]].mean() for f in range(5)]); out[m] = lp[k][m]
    return out
R = {n: honest(n) for n in ['q14v5', 'q8v5', 'll8v5']}
nz = np.load('data/oof2/darren2049_ntl-native-expert-oof/native_oof.npz'); NAT = nz['lp'].astype(float)
st = np.load('data/oof/stack_oof.npz'); folds = st['folds']; S = st['lp'].astype(float)
Q = np.load('feats/oof_cands.npz')['q06pq17_centered']        # our reader, OOF on the same prompt-grouped folds
def cen(L, grp):
    L = L.copy()
    for c in np.unique(grp):
        m = grp == c
        if m.sum() >= 2: L[m] -= L[m].mean(0)
    return L
GRP = np.zeros(len(tr), int)
for f in range(5): b = folds == f; GRP[b] = recover_groups(tr.text.values[b], 0.90) + 1000 * f
for n, L in R.items(): print(f'{n:6s} alone BA={bacc(y, L.argmax(1)):.4f}')
print(f'native alone BA={bacc(y, NAT.argmax(1)):.4f} | tbn stack alone BA={bacc(y, S.argmax(1)):.4f} | ours alone BA={bacc(y, Q.argmax(1)):.4f}')
plain = (3 * R['q14v5'] + 2 * R['q8v5'] + 1 * R['ll8v5']) / 6
twin = (3 * cen(R['q14v5'], GRP) + 2 * cen(R['q8v5'], GRP) + cen(R['ll8v5'], GRP)) / 6
base_variants = {'L24 plain (3/2/1)': plain, 'L24 plain + centred twins': plain + 0.35 * twin,
                 'L24 plain + twins, then native share 0.4': 0.6 * log_softmax(plain + 0.35 * twin, 1) + 0.4 * NAT}
for name, B in base_variants.items():
    B = log_softmax(B, 1); line = f'{name:42s} base={bacc(y, B.argmax(1)):.4f}'
    for w in [0.1, 0.2]: line += f' | +ours w={w}: {bacc(y, (B + w * Q).argmax(1)):.4f}'
    pa = np.zeros(len(y), int); pb = np.zeros(len(y), int)
    for f in range(5):
        b = folds == f; pa[b] = assign(B[b], GRP[b]); pb[b] = assign(log_softmax(B[b] + 0.2 * Q[b], 1), GRP[b])
    print(line + f' || with assignment: base={bacc(y, pa):.4f} +ours(0.2)={bacc(y, pb):.4f}')
# how correlated is our reader with the pipeline's centred twins vs with tbn's stack?
def agree(A, B): return float((A.argmax(1) == B.argmax(1)).mean())
print(f'agreement ours vs tbn stack={agree(Q, S):.3f} | ours vs L24 twin={agree(Q, twin):.3f} | ours vs L24 plain={agree(Q, plain):.3f}')
