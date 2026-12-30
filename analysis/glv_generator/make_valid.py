"""Usable random GLV systems by brute force, for small species counts S.

Usable: positive equilibrium, locally stable, and a run from a small random start stays below 50.
Laws: r ~ Exp(2), A_ii ~ -Exp(2), A_ij ~ N(0,1), x0 ~ Exp(0.1). Also records how many draws each
S needed; that count is the cost a learned generator has to beat.
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

OUT = Path("/mnt/storage/shared/TimeSeries/glv_generator")


def bounded(r, A, u, h=.02, steps=1000):
    live = np.ones(len(r), bool)
    f = lambda u: r + np.einsum("bij,bj->bi", A, np.exp(np.minimum(u, 8)))
    with np.errstate(all="ignore"):
        for _ in range(steps):
            a = f(u); b = f(u + h / 2 * a); c = f(u + h / 2 * b); d = f(u + h * c)
            u = u + h / 6 * (a + 2 * b + 2 * c + d); live &= np.isfinite(u).all(1) & (u.max(1) < np.log(50))
    return live


def usable(r, A, x0):
    x = np.linalg.solve(A, -r[..., None])[..., 0]
    k = np.flatnonzero((x > 0).all(1))
    if len(k):
        k = k[np.linalg.eigvals(x[k][:, :, None] * A[k]).real.max(1) < 0]
    return k[bounded(r[k], A[k], np.log(x0[k]))] if len(k) else k


def work(a):
    S, seed, B = a
    rng = np.random.default_rng([S, seed, 911]); i = np.arange(S)
    A = rng.normal(size=(B, S, S)); A[:, i, i] = -rng.exponential(2, (B, S))
    r, x0 = rng.exponential(2, (B, S)), rng.exponential(.1, (B, S))
    k = usable(r, A, x0)
    return B, r[k].astype(np.float32), A[k].astype(np.float32), x0[k].astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sizes", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8, 9, 10, 12])
    ap.add_argument("--target", type=int, default=40000); ap.add_argument("--seconds", type=float, default=420); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for S in a.sizes:
        path = OUT / f"valid_S{S}.npz"
        if path.exists():
            continue
        t, n, rows = time.time(), 0, []
        with Pool(a.workers) as pool:
            for B, *row in pool.imap_unordered(work, ((S, s, 20000) for s in range(10 ** 7))):
                n += B; rows.append(row)
                if sum(len(q[0]) for q in rows) >= a.target or time.time() - t > a.seconds:
                    pool.terminate(); break
        r, A, x0 = (np.concatenate(v) for v in zip(*rows))
        np.savez(path, r=r, A=A, x0=x0, draws=n)
        print(json.dumps({"S": S, "usable": len(r), "draws": n, "draws_per_usable": round(n / max(len(r), 1)), "seconds": round(time.time() - t)}), flush=True)
