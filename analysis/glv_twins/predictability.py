"""Can we tell beforehand which new experiments are predictable?

Claim: all GLV laws consistent with the data agree on a new run iff, for every species present, the new
states (1, x) lie in the span of the observed states. With noise this becomes a leverage: for species j,
W_new C_j W_new', C_j = posterior covariance of row j. "sensitivity" also passes it through the linearized
dynamics. Scores use only the twin's OWN predicted run, never the truth, and are compared with the twin's real error.
"""
import sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr
from twins import DATA, EVERY, H, SIG, STEPS, rms, run
from experiments import T, subset


def one(a):
    S, i, r, A, x0, k = a; rng = np.random.default_rng([S, i, 8]); x = np.linalg.solve(A, -r); N = 24
    amt = lambda n: np.maximum(rng.exponential(.1, (n, S)), 1e-4); rep = lambda v: np.repeat(v[None], N, 0)
    s0 = amt(k); s0[0] = np.maximum(x0, 1e-4)
    U, I = run(np.repeat(r[None], k, 0), np.repeat(A[None], k, 0), s0); W = (I - T[None, :, None] * x).reshape(-1, S)
    G = W.T @ W / SIG ** 2; C, M = [], []
    for j in range(S):
        P = np.ones(S); P[j] = .25; m = np.zeros(S); m[j] = -2.; c = np.linalg.inv(G + np.diag(P)); C.append((c + c.T) / 2); M.append(c @ (G @ A[j] + P * m))
    for _ in range(300):
        B = np.stack([M[j] + np.linalg.cholesky(C[j]) @ rng.normal(size=S) for j in range(S)]); q = -B @ x
        if (q > 0).all() and (np.diag(B) < 0).all() and np.linalg.eigvals(x[:, None] * B).real.max() < 0:
            break
    else:
        return None
    on = np.stack([subset(rng, S) if n % 2 else np.ones(S, bool) for n in range(N)]); new = amt(N) * on
    pu, pi = run(rep(q), rep(B), new); tu = run(rep(r), rep(A), new)[0]; err = rms(pu, tu)
    w = pi - T[None, :, None] * x; C = np.stack(C)
    lev = np.sqrt(np.einsum("nti,jik,ntk->ntj", w, C, w)); lev = np.array([lev[n][:, on[n]].mean() for n in range(N)])
    X = np.exp(pu); D = np.stack([np.linalg.cholesky(c) for c in C]); Z = rng.normal(size=(30, S, S)); dA = np.einsum("jik,zjk->zji", D, Z)
    f = np.einsum("zji,nti->zntj", dA, X - x); d = np.zeros((30, N, S)); acc = 0.; dt = H * EVERY / 10
    for t in range(len(T)):
        for _ in range(10):
            d = np.clip(d + dt * (f[:, :, t] + np.einsum("ji,ni,zni->znj", B, X[:, t], d)), -10, 10) * on
        acc = acc + d ** 2
    sens = np.sqrt((acc / len(T)).mean((0, 2)))
    near = np.array([np.sqrt(((np.log(v + 1e-3) - np.log(s0 + 1e-3)) ** 2).mean(1)).min() for v in new])
    R = lambda s: spearmanr(s, err)[0]
    return S, k, R(sens), R(lev), R(near), R(-on.sum(1)), np.median(err[np.argsort(sens)[:6]]), np.median(err[np.argsort(sens)[-6:]])


if __name__ == "__main__":
    n = int(sys.argv[1]); jobs = []
    for S in (5, 7, 10, 12):
        with np.load(DATA / f"valid_S{S}.npz") as z:
            jobs += [(S, i, *(z[c][i].astype(float) for c in ("r", "A", "x0")), k) for i in range(500, 500 + n) for k in (1, 2)]
    with Pool(12) as p:
        R = np.array([o for o in p.imap_unordered(one, jobs) if o is not None], float)
    print("rank correlation with the real error: sensitivity, leverage, distance to nearest start, species missing | error in safest and riskiest quarter")
    for S in np.unique(R[:, 0]):
        for k in (1, 2):
            q = R[(R[:, 0] == S) & (R[:, 1] == k)]; m = np.nanmean(q, 0); print(f"S={int(S):2d} runs={k}: {m[2]:.2f} {m[3]:.2f} {m[4]:.2f} {m[5]:.2f} | {np.median(q[:, 6]):.3f} {np.median(q[:, 7]):.3f}  n={len(q)}")
