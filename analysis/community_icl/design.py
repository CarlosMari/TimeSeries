"""Choosing a community on purpose: from 150 untested real communities, pick the one predicted to
give the most of a target species, then look at what the lab measured.

Score = measured yield of the pick, scaled so 0 = average candidate and 1 = best candidate.
Averaged over target species and 8 dev splits.
"""
import sys
import numpy as np
import torch
from glv_baseline import OUT, fit
from model import Net
from real import load, predict, splits
torch.set_num_threads(4)
c = torch.load(OUT.parents[1] / f"model_ckpts/community_icl/{sys.argv[1]}.pth", map_location="cuda", weights_only=True)
net = Net(c["d"], c["layers"]).cuda(); net.load_state_dict(c["state"]); torch.manual_seed(1)
Pm, Ym, P, Y = load("dev"); small = P.sum(1) > 0


def score(h, y, p):
    s = []
    for j in range(25):
        k = np.flatnonzero(p[:, j])
        if len(k) >= 10 and y[k, j].max() > .02:
            s.append((y[k[h[k, j].argmax()], j] - y[k, j].mean()) / (y[k, j].max() - y[k, j].mean()))
    return np.mean(s)


for n in (0, 10, 25, 50):
    sp = list(splits(len(P), n)); jobs = [(np.concatenate([Pm, P[t]]), np.concatenate([Ym, Y[t]]), P[q]) for t, q in sp]
    g = fit(jobs, 2., 250, "cpu")
    a = np.array([[score(predict(net, *j), Y[q], P[q]), score(g[b], Y[q], P[q]), score(1. / P[q].sum(1, keepdims=True) * np.ones(25), Y[q], P[q])] for b, (j, (t, q)) in enumerate(zip(jobs, sp))])
    print(f"tested {n:2d}: ours {a[:, 0].mean():.2f}  gLV {a[:, 1].mean():.2f}  pick the smallest mix {a[:, 2].mean():.2f}  | ours beats gLV in {(a[:, 0] > a[:, 1]).sum()}/8", flush=True)
