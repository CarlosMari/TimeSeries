"""Fair opponent for the amortized model: MCMC with the same prior and likelihood.

Differential-evolution MCMC (ter Braak 2006) on log-parameters, mixed with Hessian-shaped
random walks. Chains start overdispersed around the saved MAP fit, so the result does not
depend on the amortized model. First half is discarded; R-hat across chains is reported.
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from multiprocessing import Pool
import sys
import numpy as np
from baselines import residuals, unpack
import task
from task import OUT, error, report, simulate, testbed

task.SUB = 6  # checked against 12 substeps in main


def energy(P, y):
    return .5 * (residuals(P, y) ** 2).sum(1)


def chain(job):
    y, start, new, seed, steps, chains = job
    rng, d, h = np.random.default_rng(seed), len(start), 1e-5
    E = np.eye(d) * h
    R = residuals(np.vstack([start + E, start - E]), y)
    J = ((R[:d] - R[d:]) / (2 * h)).T
    w, V = np.linalg.eigh(J.T @ J)
    L = V / np.sqrt(np.maximum(w, .3))  # broad directions capped near the prior width
    P = start + 1. * rng.normal(size=(chains, d)) @ L.T
    U, scale, kept, acc = energy(P, y), 2.38 / np.sqrt(d), [], 0
    for t in range(steps):
        ok = np.zeros(chains, bool)
        for half in np.split(rng.permutation(chains), 2):  # partners come from the other half: valid in parallel
            other = np.setdiff1d(np.arange(chains), half)
            m = len(half)
            if rng.random() < .8:
                a = other[rng.integers(m, size=m)]; b = other[rng.integers(m, size=m)]
                g = 1. if t % 10 == 0 else scale / np.sqrt(2) * rng.choice([.5, 1.], size=(m, 1))
                Q = P[half] + g * (P[a] - P[b]) + 1e-4 * rng.normal(size=(m, d))
            else:
                Q = P[half] + scale * rng.choice([.1, .4], size=(m, 1)) * rng.normal(size=(m, d)) @ L.T
            W = energy(Q, y)
            k = np.log(rng.random(m)) < U[half] - W
            P[half[k]], U[half[k]] = Q[k], W[k]
            ok[half] = k
        if t < steps // 2:
            scale *= np.exp((ok.mean() - .25) * .1)
        else:
            acc += ok.mean()
            if t % (steps // 16) == 0:
                kept.append(P.copy())
    K = np.stack(kept); r, A, _ = unpack(K.reshape(-1, d))
    x = simulate(r, A, np.repeat(new[None], len(r), 0))
    q = np.log(np.maximum(np.nan_to_num(x[:, :, 32], nan=50), 1e-6)).reshape(len(K), chains, 7)
    B, Wv = q.mean(0).var(0, ddof=1), q.var(0, ddof=1).mean(0)
    rhat = np.sqrt((Wv + B) / np.maximum(Wv, 1e-12))
    return np.nanmedian(x, 0), *np.nanquantile(x, [.05, .95], axis=0), rhat.max(), acc / (steps - steps // 2), A.mean(0)


if __name__ == "__main__":
    n, steps, chains = (int(v) for v in sys.argv[1:4])
    d, base = testbed(), np.load(OUT / "prototype_baselines.npz")
    flow = np.load(OUT / "prototype_flow.npz")
    fine = simulate(d["r"][:n], d["A"][:n], d["x0"][:n])
    print("max integration difference from stored data", np.abs(fine - d["clean"][:n]).max().round(5))
    jobs = [(d["y"][i], base["map_1_start_params"][i], d["new_x0"][i], i, steps, chains) for i in range(n)]
    with Pool(22) as pool:
        out = pool.map(chain, jobs, chunksize=1)
    med, lo, hi, rhat, acc, A = (np.stack(v) for v in zip(*out))
    e, truth, off = error(med, d["truth"][:n]), d["truth"][:n], ~np.eye(7, dtype=bool)
    for k in ("regression", "map_1_start"):
        report(k, base[k][:n])
    report("flow", flow["flow"][:n])
    report("mcmc posterior median", e, f"A corr {np.corrcoef(A[:, off].ravel(), d['A'][:n][:, off].ravel())[0, 1]:.2f}")
    for cut in (1.1, 1.2, 1.5):
        g = rhat < cut
        if g.sum() > 4:
            print(f"R-hat<{cut}: n={g.sum()} mcmc {np.median(e[g]):.3f} flow {np.median(flow['flow'][:n][g]):.3f} regression {np.median(base['regression'][:n][g]):.3f}")
    print("90% coverage", np.mean((truth >= lo) & (truth <= hi)).round(3), "| R-hat median/90th pct", np.quantile(rhat, [.5, .9]).round(2), "| acceptance", acc.mean().round(2))
    np.savez(OUT / "prototype_mcmc.npz", mcmc=e, lo=lo, hi=hi, rhat=rhat, steps=steps, chains=chains)
