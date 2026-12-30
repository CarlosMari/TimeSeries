"""Low-data baselines on exactly the splits used for the in-context model."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
import json, sys
from multiprocessing import Pool
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from real import load, r2, splits

S = 25


def fit_predict(kind, P, Y, Q):
    H = np.zeros(Q.shape)
    if kind.startswith("pooled"):  # one model for all species: who am I, who else is here, how many
        f = lambda p, j: np.concatenate([np.eye(S)[j], p * 1., [p.sum(), 1 / p.sum()]])
        X, y = zip(*[(f(P[i], j), Y[i, j]) for i, j in np.argwhere(P)])
        m = (ExtraTreesRegressor if "extra" in kind else RandomForestRegressor)(300, min_samples_leaf=2, max_features=.5, n_jobs=1, random_state=0).fit(np.array(X), np.sqrt(y))
        w = np.argwhere(Q); H[tuple(w.T)] = m.predict(np.array([f(Q[i], j) for i, j in w])) ** 2
        return H
    for j in range(S):
        t = P[:, j]; X, y = P[t] * 1., Y[t, j]; q = Q[:, j]
        if not q.any():
            continue
        g = lambda p: np.column_stack([p, 1 / p.sum(1)])
        if kind == "species mean":
            H[q, j] = y.mean()
        elif kind == "species mean / richness":
            a = 1 / P[t].sum(1); b = 1 / Q[q].sum(1); H[q, j] = b * (a @ y) / (a @ a) * .5 + y.mean() * .5
        elif kind == "forest per species":
            H[q, j] = RandomForestRegressor(200, n_jobs=1, random_state=0).fit(g(X), y).predict(g(Q[q] * 1.))
        elif kind == "gaussian process":
            k = ConstantKernel(.1, (1e-3, 10)) * RBF(2., (.3, 30)) + WhiteKernel(.05, (1e-4, 1))
            m = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(X, np.sqrt(y)); H[q, j] = np.maximum(m.predict(Q[q] * 1.), 0) ** 2
    return H


def job(a):
    kind, n, rep = a
    Pm, Ym, P, Y = load("dev"); t, q = list(splits(len(P), n))[rep]
    return kind, n, r2(fit_predict(kind, np.concatenate([Pm, P[t]]), np.concatenate([Ym, Y[t]]), P[q]), Y[q], P[q])


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    kinds = ["species mean", "species mean / richness", "forest per species", "gaussian process", "pooled forest", "pooled extra trees"]; sizes = (0, 10, 25, 50, 100, 200)
    with Pool(6) as pool:
        res = pool.map(job, [(k, n, r) for k in kinds for n in sizes for r in range(8)], chunksize=1)
    for k in kinds:
        print(f"{k:26s}", {n: round(float(np.mean([v for a, b, v in res if a == k and b == n])), 3) for n in sizes}, flush=True)
