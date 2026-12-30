"""Classical rival and ground truth: elliptical slice sampling restricted to valid systems.

All parameters are written as standard normals (exponentials through their quantiles), so the
prior is Gaussian and the "likelihood" is just valid / not valid. Chains start from one easy
system. The bounded-run condition is applied afterwards, as in make_valid.py.
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, time
from multiprocessing import Pool
import numpy as np
from scipy.special import log_ndtr
from make_valid import OUT, bounded


def params(z, S):
    A = z[:, S:].reshape(-1, S, S).copy(); i = np.arange(S)
    q = lambda v: -2 * log_ndtr(-v)  # normal -> Exp(mean 2)
    A[:, i, i] = -q(A[:, i, i])
    return q(z[:, :S]), A


def valid(z, S):
    r, A = params(z, S)
    x = np.linalg.solve(A, -r[..., None])[..., 0]
    ok = (x > 0).all(1) & np.isfinite(x).all(1); k = np.flatnonzero(ok)
    if len(k):
        ok[k] = np.linalg.eigvals(x[k][:, :, None] * A[k]).real.max(1) < 0
    return ok


def features(r, A):
    S = r.shape[1]; o = ~np.eye(S, dtype=bool); x = np.linalg.solve(A, -r[..., None])[..., 0]
    a = A[:, o]; b = A.transpose(0, 2, 1)[:, o]
    return np.column_stack([r.mean(1), -A[:, ~o].mean(1), a.mean(1), a.std(1), (a * b).mean(1), np.log(x).mean(1), np.log(x).std(1), np.linalg.eigvals(x[:, :, None] * A).real.max(1)])


NAMES = ["mean r", "mean self-limit", "mean interaction", "sd interaction", "reciprocity", "mean log x*", "sd log x*", "slowest rate"]


def chain(a):
    S, seed, secs, C = a
    rng = np.random.default_rng([S, seed, 5]); d = S + S * S
    z = np.zeros((C, d)); z[:, S + np.arange(S) * (S + 1)] = 1.2
    t0, it, keep = time.time(), 0, []
    while time.time() - t0 < secs:
        nu = rng.normal(size=z.shape); th = rng.uniform(0, 2 * np.pi, C); lo, hi = th - 2 * np.pi, th.copy(); todo = np.arange(C)
        while len(todo):
            p = z[todo] * np.cos(th[todo])[:, None] + nu[todo] * np.sin(th[todo])[:, None]
            ok = valid(p, S); z[todo[ok]] = p[ok]; todo = todo[~ok]
            neg = th[todo] < 0; lo[todo[neg]] = th[todo[neg]]; hi[todo[~neg]] = th[todo[~neg]]
            th[todo] = rng.uniform(lo[todo], hi[todo])
        it += 1
        if it % max(1, S // 2) == 0:
            keep.append(z.copy())
    K = np.stack(keep[len(keep) // 3:]); r, A = params(K.reshape(-1, d), S)
    return it, features(r, A).reshape(len(K), C, -1), z


if __name__ == "__main__":
    secs = float(sys.argv[1])
    for S in map(int, sys.argv[2:]):
        W, C = 10, 16
        with Pool(W) as pool:
            out = pool.map(chain, [(S, s, secs, C) for s in range(W)])
        n = min(len(o[1]) for o in out); F = np.concatenate([o[1][-n:] for o in out], 1)  # draws x chains x features
        ww, B = F.var(0, ddof=1).mean(0), F.mean(0).var(0, ddof=1); rhat = np.sqrt((ww + B) / ww)
        ess = F.shape[1] * F.shape[0] * ww / np.maximum(F.shape[0] * B, 1e-12); ess = np.minimum(ess, F.shape[0] * F.shape[1])
        z = np.concatenate([o[2] for o in out]); r, A = params(z, S)
        x0 = np.random.default_rng(1).exponential(.1, r.shape); b = bounded(r, A, np.log(x0)).mean()
        print(f"\nS={S}: {np.mean([o[0] for o in out]):.0f} iterations/chain, worst R-hat {rhat.max():.2f}, about {ess.min() / (W * secs):.2f} independent systems per core-second; bounded {b:.2f}")
        p = OUT / f"valid_S{S}.npz"; ref = None
        if p.exists():
            with np.load(p) as q:
                ref = features(q["r"][:20000].astype(float), q["A"][:20000].astype(float)).mean(0)
        for j, nm in enumerate(NAMES):
            print(f"   {nm:18s} {F[..., j].mean():8.3f}" + (f"   brute force {ref[j]:8.3f}" if ref is not None else ""), flush=True)
        np.savez(OUT / f"slice_S{S}.npz", r=r, A=A, feature_mean=F.mean((0, 1)), feature_sd=F.std((0, 1)), rhat=rhat)
