"""Real communities: does distance from the span of tested communities predict the gLV fit's errors?

Species i, new community with predicted endpoint v: leverage v'(V_i'V_i + lam)^-1 v, V_i = measured tested
communities containing i. lam = .03 fixed beforehand (20% equation noise, prior sd 1.2), not tuned.
Large abundances have large errors anyway, so the rank correlation is also given with predicted size removed.
"""
import numpy as np
from scipy.stats import rankdata
from glv_baseline import fit
from real import load, splits
import torch
torch.set_num_threads(6)
Pm, Ym, P, Y = load("dev"); c = lambda a, b: np.corrcoef(a, b)[0, 1]


def partial(a, b, z):
    a, b, z = map(rankdata, (a, b, z)); f = lambda u: u - np.polyval(np.polyfit(z, u, 2), z)
    return c(f(a), f(b))


for n in (10, 25, 50, 100):
    sp = list(splits(len(P), n, 6)); jobs = [(np.concatenate([Pm, P[t]]), np.concatenate([Ym, Y[t]]), P[q]) for t, q in sp]
    H = fit(jobs, 2., 250, "cpu", True); out = []
    for b, (p, y, q) in enumerate(jobs):
        h, truth = H[b][:len(q)], Y[sp[b][1]]; L = np.zeros_like(h)
        for i in range(25):
            V = y[p[:, i]]; L[:, i] = np.einsum("ni,ij,nj->n", h, np.linalg.inv(V.T @ V + .03 * np.eye(25)), h)
        near = np.repeat(np.array([(p != u).sum(1).min() for u in q])[:, None], 25, 1)
        e = np.abs(np.sqrt(h) - np.sqrt(truth))[q]; s, d, z = L[q], near[q], h[q]
        o = np.argsort(s); k = len(o) // 4
        out.append((c(rankdata(s), rankdata(e)), c(rankdata(z), rankdata(e)), partial(s, e, z), partial(d + 1e-6 * s, e, z), e[o[:k]].mean(), e[o[-k:]].mean()))
    m, lo = np.mean(out, 0), np.min(out, 0)
    print(f"tested {n:3d}: leverage {m[0]:.2f}, predicted size alone {m[1]:.2f} | size removed: leverage {m[2]:.2f} (lowest split {lo[2]:.2f}), nearest tested mix {m[3]:.2f} | error, lowest and highest leverage quarter {m[4]:.3f} {m[5]:.3f}", flush=True)
