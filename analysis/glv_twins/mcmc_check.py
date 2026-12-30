"""Exact check of the twins: MCMC over (r, A) through the full nonlinear simulator.

Data: one run, 30 noisy samples of ln x (SIG); start known, equilibrium NOT known. Prior: r and -A_ii ~ Exp(2),
A_ij ~ N(0,1), feasible and stable. Proposal: Crank-Nicolson steps around the linear-Gaussian
approximation, corrected by the exact posterior ratio, so the approximation only affects speed.
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import twins
from twins import DATA, OUT, SIG, rms

from twins import LOW, run
T = .5 * np.arange(1, 31)


def reference(I, y, present, S, sig=SIG, seen=None):
    """Row-wise Gaussian posterior of (r_j, A_j) from stacked runs. I, y: (k, T, S)."""
    M, C = np.zeros((S, S + 1)), np.zeros((S, S + 1, S + 1)); phi = np.concatenate([np.broadcast_to(T[None, :, None], I.shape[:2] + (1,)), I], 2)
    for j in range(S):
        k = present[:, j][:, None] & (np.ones(y.shape[:2], bool) if seen is None else seen[..., j]); f, v = phi[k], y[k][:, j]
        m = np.zeros(S + 1); m[0], m[j + 1] = 2., -2.; P = np.ones(S + 1); P[0] = P[j + 1] = .25
        c = np.linalg.inv(f.T @ f / sig ** 2 + np.diag(P)); C[j] = (c + c.T) / 2; M[j] = C[j] @ (f.T @ v / sig ** 2 + P * m)
    return M, C


def allowed(z):
    r, A = z[..., 0], z[..., 1:]; S = r.shape[1]
    ok = (r > 0).all(1) & (np.diagonal(A, axis1=1, axis2=2) < 0).all(1); k = np.flatnonzero(ok)
    if len(k):
        x = np.linalg.solve(A[k], -r[k][..., None])[..., 0]
        ok[k] = (x > 0).all(1) & (np.linalg.eigvals(x[:, :, None] * A[k]).real.max(1) < 0)
    return ok


def one(a):
    twins.H, twins.STEPS, twins.EVERY = .025, 600, 20  # data and sampler share this step, so the comparison is consistent
    S, i, r, A, x0, secs = a; rng = np.random.default_rng([S, i, 21]); N = 24; o = ~np.eye(S, dtype=bool); x0 = np.maximum(x0, 1e-4)
    U, I = run(r[None], A[None], x0[None]); y = U + SIG * rng.normal(size=U.shape)
    M, C = reference(I, y - np.log(x0), np.ones((1, S), bool), S); L = np.stack([np.linalg.cholesky(c) for c in C]); Li = np.linalg.inv(L)

    def excess(z):  # log posterior minus log reference
        u = run(z[..., 0], z[..., 1:], np.repeat(x0[None], len(z), 0))[0]
        d = z[..., 1:][:, ~o]
        return -.5 * ((u - y) ** 2).sum((1, 2)) / SIG ** 2 - .5 * z[..., 0].sum(1) + .5 * d.sum(1) - .5 * (z[..., 1:][:, o] ** 2).sum(1) + .5 * (np.einsum("jik,njk->nji", Li, z - M) ** 2).sum((1, 2))
    truth = np.concatenate([r[:, None], A], 1); z = np.repeat(truth[None], N, 0); e = excess(z); beta = np.full(N, .1); keep = []; t0 = time.time(); it = 0
    while time.time() - t0 < secs:
        p = M + np.sqrt(1 - beta ** 2)[:, None, None] * (z - M) + beta[:, None, None] * np.einsum("jik,njk->nji", L, rng.normal(size=z.shape))
        ok = allowed(p); f = np.full(N, -np.inf); f[ok] = excess(p[ok]) if ok.any() else 0; acc = np.log(rng.random(N)) < f - e
        z[acc], e[acc] = p[acc], f[acc]; it += 1
        if time.time() - t0 < secs * .3:
            beta = np.clip(beta * np.exp(.05 * (acc - .25)), 1e-3, 1.)
        elif it % 5 == 0:
            keep.append(z.copy())
    K = np.stack(keep); w = K.var(0, ddof=1).mean(0); rh = np.sqrt((w + K.mean(0).var(0, ddof=1)) / w)
    ref = M + np.einsum("jik,njk->nji", L, rng.normal(size=(4000, S, S + 1))); ref = ref[allowed(ref)][:200]; mc = K.reshape(-1, S, S + 1)[rng.integers(0, K.shape[0] * N, 200)]
    new = np.maximum(rng.exponential(.1, S), 1e-4); R = lambda v: np.repeat(v[None], len(v0), 0); s = []
    for v0 in (mc, ref):
        if len(v0) < 5:
            s += [np.nan] * 4; continue
        s += [np.mean(np.sign(v0[..., 1:][:, o]) != np.sign(A[o])), np.mean([np.corrcoef(b[:, 1:][o], A[o])[0, 1] for b in v0]),
              np.median(rms(run(v0[..., 0], v0[..., 1:], R(x0))[0], U)), np.median(rms(run(v0[..., 0], v0[..., 1:], R(new))[0], run(r[None], A[None], new[None])[0]))]
    return S, it, np.quantile(rh, .95), *s


if __name__ == "__main__":
    n, secs = int(sys.argv[1]), float(sys.argv[2]); jobs = []
    for S in (3, 5, 7):
        with np.load(DATA / f"valid_S{S}.npz") as z:
            jobs += [(S, i, *(z[c][i].astype(float) for c in ("r", "A", "x0")), secs) for i in range(900, 900 + n)]
    with Pool(8) as p:
        R = np.array(p.map(one, jobs, chunksize=1), float)
    (OUT / "mcmc_check.json").write_text(json.dumps(np.round(R, 4).tolist()))
    print("MCMC vs approximation: wrong signs | interaction corr | same-start rms | new-start rms")
    for S in (3, 5, 7):
        q = R[R[:, 0] == S]; m = np.nanmedian(q, 0)
        print(f"S={S}: iterations {m[1]:.0f}, R-hat (95th pct) median {m[2]:.2f} worst {q[:, 2].max():.2f} | {m[3]:.0%} vs {m[7]:.0%} | {m[4]:.2f} vs {m[8]:.2f} | {m[5]:.3f} vs {m[9]:.3f} | {m[6]:.3f} vs {m[10]:.3f}  n={len(q)}")
