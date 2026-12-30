"""Twins: GLV systems with (almost) the same curve but different interactions.

With the equilibrium x* fixed, r = -A x*, so ln x(t) - ln x(0) = A W(t), W(t) = integral of (x - x*).
Observing ln x with error SIG therefore informs each row of A only through G = W'W / SIG^2.
  seen directions per row = trace of G (G + P)^-1, P = prior precision
A twin keeps what the curve pins down and redraws the rest from the prior (the Gaussian
approximation of the posterior, which ignores the error in W). It is then checked by simulating the
full nonlinear system: same start, a new start, and one species removed.
"""
import os, sys
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from multiprocessing import Pool
from pathlib import Path
import json
import numpy as np

DATA = Path("/mnt/storage/shared/TimeSeries/glv_generator"); OUT = Path(__file__).resolve().parents[2] / "results/glv_twins"
H, STEPS, EVERY, SIG = .0125, 1200, 40, .05  # 15 time units, 30 samples, 5% error; coarser steps break fast systems
LOW = -30.  # samples below this are numerically extinct (clipped at -40) and carry no information


def run(r, A, x0):
    """Log abundance at the samples (B, T, S) and the running integral of x."""
    off = x0 <= 0; u = np.where(off, -700., np.log(np.maximum(x0, 1e-300))); I = np.zeros_like(u); U, J = [], []
    f = lambda u: r + np.einsum("bij,bj->bi", A, np.exp(np.minimum(u, 6)))
    with np.errstate(all="ignore"):
        for k in range(1, STEPS + 1):
            a = f(u); b = f(u + H / 2 * a); c = f(u + H / 2 * b); d = f(u + H * c)
            n = np.clip(np.nan_to_num(u + H / 6 * (a + 2 * b + 2 * c + d), nan=6.), -40, 6); n[off] = -700.  # an absent species stays absent
            m = np.exp(np.minimum(u + H / 2 * b, 6)); I = I + H / 6 * (np.exp(u) + 4 * m + np.exp(n)); u = n
            if k % EVERY == 0:
                U.append(u); J.append(I)
    return np.stack(U, 1), np.stack(J, 1)


def rms(a, b, floor=1e-3):
    """RMS difference of log abundance; anything below the detection floor counts as equal."""
    g = lambda v: np.log(np.exp(v) + floor)
    return np.sqrt(((g(a) - g(b)) ** 2).mean((-2, -1)))


def one(a):
    S, i, r, A, x0, new = a
    rng = np.random.default_rng([S, i]); K = 40; x = np.linalg.solve(A, -r)
    U, I = run(r[None], A[None], x0[None]); t = H * EVERY * np.arange(1, U.shape[1] + 1)
    W = I[0] - t[:, None] * x
    B, seen = np.zeros((K, S, S)), []
    for j in range(S):
        w = W[U[0, :, j] > LOW]; G = w.T @ w / SIG ** 2
        P = np.ones(S); P[j] = .25; m = np.zeros(S); m[j] = -2.
        C = np.linalg.inv(G + np.diag(P)); seen.append(np.trace(C @ G))
        B[:, j] = C @ (G @ A[j] + P * m) + rng.normal(size=(K, S)) @ np.linalg.cholesky((C + C.T) / 2).T
    q = -B @ x; good = (q > 0).all(1) & (np.diagonal(B, axis1=1, axis2=2) < 0).all(1)
    good &= np.linalg.eigvals(x[:, None] * B).real.max(1) < 0
    B, q = B[good], q[good]; n = len(B)
    if n == 0:
        return S, np.mean(seen), 0., *[np.nan] * 7
    rep = lambda v: np.repeat(v[None], n, 0); o = ~np.eye(S, dtype=bool)
    same = rms(run(q, B, rep(x0))[0], U)
    other = rms(run(q, B, rep(new))[0], run(r[None], A[None], new[None])[0])
    y = new.copy(); y[rng.integers(S)] = 0.
    gone = rms(run(q, B, rep(y))[0], run(r[None], A[None], y[None])[0])
    return (S, np.mean(seen), good.mean(), np.median(same), np.mean(same < 2 * SIG), np.median(other), np.median(gone),
            np.mean([np.corrcoef(b[o], A[o])[0, 1] for b in B]), np.mean(np.sign(B[:, o]) != np.sign(A[o])), np.linalg.matrix_rank(W, tol=SIG * 1.))


if __name__ == "__main__":
    N = int(sys.argv[1]); jobs = []; rng = np.random.default_rng(0)
    for S in (3, 4, 5, 6, 7, 8, 9, 10, 12, 25):
        with np.load(DATA / f"{'slice' if S > 12 else 'valid'}_S{S}.npz") as z:
            r, A = z["r"][:N].astype(float), z["A"][:N].astype(float); x0 = z["x0"][:N].astype(float) if "x0" in z.files else rng.exponential(.1, r.shape)
        jobs += [(S, i, r[i], A[i], x0[i], rng.exponential(.1, S)) for i in range(len(r))]
    with Pool(10) as p:
        R = np.array(p.map(one, jobs, chunksize=4), float)
    OUT.mkdir(parents=True, exist_ok=True); names = ["S", "seen", "valid", "same_curve_rms", "indistinguishable", "new_start_rms", "species_removed_rms", "interaction_corr", "sign_flips", "rank"]
    (OUT / "twins.json").write_text(json.dumps({"columns": names, "rows": np.round(R, 4).tolist()}))
    print("S | seen directions of S (share) | valid twins | RMS log difference: same start, new start, species removed | twins within 10% | interaction corr, wrong signs")
    for S in np.unique(R[:, 0]):
        q = R[R[:, 0] == S]; m = np.nanmean(q, 0); d = np.nanmedian(q, 0)
        print(f"{int(S):2d} | {m[1]:.2f} ({m[1] / S:.0%}) | {m[2]:.2f} | {d[3]:.3f} {d[5]:.3f} {d[6]:.3f} | {m[4]:.2f} | {m[7]:.2f} {m[8]:.0%}  n={len(q)}")
