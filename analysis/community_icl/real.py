"""Real 48 h communities (Baranwal et al. 2022 file M2) and matched low-data evaluation."""
import numpy as np
import pandas as pd
import torch
from model import mean

FILE = "/mnt/storage/shared/TimeSeries/external/venturelli/baranwal_m2.csv"


def load(part):
    """'dev' and 'test' are disjoint halves of the multi-species communities; both share monocultures."""
    d = pd.read_csv(FILE); sp = [c for c in d if c.endswith("_OD")]
    a = d[d.Time == 0].groupby("Experiments")[sp].mean(); b = d[d.Time == 48].groupby("Experiments")[sp].mean().loc[a.index]
    P, Y = a.values > 0, b.values
    k = P.sum(1); mono = np.flatnonzero(k == 1)
    mono = mono[np.argsort(P[mono].argmax(1))]
    rest = np.random.default_rng(2026).permutation(np.flatnonzero(k > 1))
    rest = rest[:len(rest) // 2] if part == "dev" else rest[len(rest) // 2:]
    return P[mono], Y[mono], P[rest], Y[rest]


def splits(m, n, reps=8, queries=150):
    for rep in range(reps):
        i = np.random.default_rng([rep, 77]).permutation(m)
        yield i[queries:queries + n], i[:queries]


def r2(h, y, P):
    h, y = h[P], y[P]
    return 1 - ((y - h) ** 2).sum() / ((y - y.mean()) ** 2).sum()


@torch.no_grad()
def predict(net, Pc, Yc, Pq, draws=4):
    P = torch.as_tensor(np.concatenate([Pc, Pq]))[None].cuda(); y = torch.zeros(P.shape, device="cuda"); y[0, :len(Pc)] = torch.as_tensor(Yc, dtype=torch.float32)
    with torch.autocast("cuda", torch.bfloat16):
        return torch.stack([mean(net(P, y, len(Pc)))[0] for _ in range(draws)]).mean(0).cpu().numpy()


def evaluate(net, part="dev", sizes=(0, 10, 25, 50, 100, 200)):
    Pm, Ym, P, Y = load(part); out = {}
    for n in sizes:
        out[n] = [r2(predict(net, np.concatenate([Pm, P[t]]), np.concatenate([Ym, Y[t]]), P[q]), Y[q], P[q]) for t, q in splits(len(P), n)]
    return out
