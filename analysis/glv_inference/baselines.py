"""Standard fits given the same 12 noisy samples: regression, and MAP with the true prior."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from multiprocessing import Pool
import sys
import numpy as np
from scipy.optimize import least_squares
from task import DT, N, OBS, OUT, SIGMA, error, report, simulate, testbed

T = OBS * DT
EYE = np.eye(N, dtype=bool)


def regression(y, lam):
    """Integral-form GLV regression with a ridge penalty centered on the prior mean."""
    area = np.concatenate([np.zeros((N, 1)), np.cumsum((y[:, 1:] + y[:, :-1]) / 2 * np.diff(T), 1)], 1)
    X = np.column_stack([T, area.T, np.ones(len(T))])
    r, A, x0 = np.zeros(N), np.zeros((N, N)), np.zeros(N)
    for i in range(N):
        prior = np.zeros(N + 2); prior[0], prior[1 + i], prior[-1] = 2, -2, np.log(y[i, 0])
        w = np.r_[.5, np.where(np.arange(N) == i, .5, 1.), 1.] * lam
        b = prior + np.linalg.lstsq(np.vstack([X, np.diag(w)]), np.r_[np.log(y[i]) - X @ prior, np.zeros(N + 2)], rcond=None)[0]
        r[i], A[i], x0[i] = b[0], b[1:-1], np.exp(b[-1])
    return r, A, x0


def unpack(p):
    p = np.atleast_2d(p)
    A = p[:, N:N + N * N].reshape(-1, N, N).copy()
    A[:, EYE] = -np.exp(np.clip(A[:, EYE], -12, 4))
    return np.exp(np.clip(p[:, :N], -12, 4)), A, np.exp(np.clip(p[:, -N:], -14, 2))


def residuals(P, y):
    r, A, x0 = unpack(P)
    x = simulate(r, A, x0)[:, :, OBS]
    fit = np.where(np.isfinite(x), (np.log(np.maximum(x, 1e-30)) - np.log(y) - SIGMA ** 2 / 2) / SIGMA, 1e3)
    # 0.5 * residual^2 is the negative log prior of log-parameters (mode at the prior mean).
    # Without the log Jacobian the exponential priors peak at zero and MAP collapses there.
    g = lambda q: np.sign(q - 1) * np.sqrt(np.maximum(2 * (q - np.log(q) - 1), 0))
    return np.column_stack([fit.reshape(len(r), -1), g(r / 2), g(-A[:, EYE] / 2), A[:, ~EYE], g(x0 / .1)])


def map_fit(y, start):
    f = lambda p: residuals(p, y)[0]

    def jac(p, h=1e-5):
        E = np.eye(len(p)) * h
        R = residuals(np.vstack([p + E, p - E]), y)
        return ((R[:len(p)] - R[len(p):]) / (2 * h)).T
    s = least_squares(f, start, jac, method="trf", max_nfev=60)
    return s.cost, s.x


def pack(r, A, x0):
    A = A.copy(); A[EYE] = np.log(np.clip(-A[EYE], .05, 20))
    return np.r_[np.log(np.clip(r, .02, 20)), A.ravel(), np.log(np.clip(x0, 1e-5, 2))]


def one(job):
    y, seed, extra = job
    rng = np.random.default_rng(seed)
    starts = [pack(*regression(y, .3))]
    for _ in range(extra):  # prior draws as extra starts
        A = rng.normal(size=(N, N)); A[EYE] = -rng.exponential(2, N)
        starts.append(pack(rng.exponential(2, N), A, y[:, 0]))
    fits = [map_fit(y, s) for s in starts]
    return fits[0], min(fits, key=lambda c: c[0])


if __name__ == "__main__":
    extra = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # 3 extra starts changed the median by 0.001
    tune, d = testbed(300, "validation", 6), testbed()
    run = lambda b, lam: simulate(*[np.stack(v) for v in list(zip(*[regression(y, lam) for y in b["y"]]))[:2]], b["new_x0"])
    lams = [.01, .03, .1, .3, 1, 3]
    best = min(lams, key=lambda l: np.median(error(run(tune, l), tune["truth"])))
    res = {"copy_first_run": error(d["clean"], d["truth"]), "regression": error(run(d, best), d["truth"])}
    report("copy the first run", res["copy_first_run"]); report(f"regression (penalty {best})", res["regression"])
    with Pool(20) as pool:
        fits = pool.map(one, [(y, i, extra) for i, y in enumerate(d["y"])], chunksize=1)
    for j, name in enumerate(("map_1_start", "map_best_start")[:1 + (extra > 0)]):
        P = np.stack([f[j][1] for f in fits]); r, A, _ = unpack(P)
        res[name] = error(simulate(r, A, d["new_x0"]), d["truth"])
        c = np.corrcoef(A[:, ~EYE].ravel(), d["A"][:, ~EYE].ravel())[0, 1]
        report(name, res[name], f"A corr {c:.2f}")
        res[name + "_params"] = P
    OUT.mkdir(parents=True, exist_ok=True); np.savez(OUT / "prototype_baselines.npz", **res)
