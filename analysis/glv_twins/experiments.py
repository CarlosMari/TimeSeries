"""Which experiments reveal the interactions? Twins after k experiments of different kinds.

  starts:   all species, random new starting amounts
  dropouts: random subsets of species (each kept with probability 1/2, at least 2)
Every set begins with one run of the full community. The equilibrium x* of the full community is taken
as known. Test: 10 random communities of the same species that were not among the experiments.
"""
import json, sys
from multiprocessing import Pool
import numpy as np
from twins import DATA, EVERY, H, LOW, OUT, SIG, STEPS, rms, run

T = H * EVERY * np.arange(1, STEPS // EVERY + 1); KS = (1, 2, 4, 8, 16)


def subset(rng, S):
    while True:
        m = rng.random(S) < .5
        if 2 <= m.sum() < S:
            return m


def one(a):
    S, i, r, A, x0 = a; rng = np.random.default_rng([S, i, 3]); x = np.linalg.solve(A, -r); K = 24; out = []
    amount = lambda n: np.maximum(rng.exponential(.1, (n, S)), 1e-4)
    many = lambda s0: run(np.repeat(r[None], len(s0), 0), np.repeat(A[None], len(s0), 0), s0)
    test = amount(10) * np.stack([subset(rng, S) for _ in range(10)]); truth = many(test)[0]
    for kind in ("starts", "dropouts"):
        s0 = amount(max(KS)); s0[0] = np.maximum(x0, 1e-4)
        if kind == "dropouts":
            s0[1:] *= np.stack([subset(rng, S) for _ in range(len(s0) - 1)])
        U, I = many(s0); W = I - T[None, :, None] * x
        W[(U.max((1, 2)) >= np.log(30))] = 0.  # discard explosive runs
        for k in KS:
            B, seen = np.zeros((K, S, S)), []
            for j in range(S):
                w = W[:k][(U[:k, :, j] > LOW) & (s0[:k, j] > 0)[:, None]]; G = w.T @ w / SIG ** 2; P = np.ones(S); P[j] = .25; m = np.zeros(S); m[j] = -2.
                C = np.linalg.inv(G + np.diag(P)); C = (C + C.T) / 2; seen.append(np.trace(C @ G))
                B[:, j] = C @ (G @ A[j] + P * m) + rng.normal(size=(K, S)) @ np.linalg.cholesky(C).T
            q = -B @ x; ok = (q > 0).all(1) & (np.diagonal(B, axis1=1, axis2=2) < 0).all(1) & (np.linalg.eigvals(x[:, None] * B).real.max(1) < 0)
            B, q = B[ok][:8], q[ok][:8]; n = len(B); o = ~np.eye(S, dtype=bool)
            if n:
                p = run(np.repeat(q, 10, 0), np.repeat(B, 10, 0), np.tile(test, (n, 1)))[0].reshape(n, 10, len(T), S)
                e = np.median(rms(p, truth[None])); c = np.mean([np.corrcoef(b[o], A[o])[0, 1] for b in B])
            else:
                e = c = np.nan
            out.append((S, kind == "dropouts", k, np.mean(seen) / S, e, c))
    return out


if __name__ == "__main__":
    N = int(sys.argv[1]); jobs = []
    for S in (3, 5, 7, 10, 12):
        with np.load(DATA / f"valid_S{S}.npz") as z:
            jobs += [(S, i, *(z[k][i].astype(float) for k in ("r", "A", "x0"))) for i in range(N)]
    with Pool(10) as p:
        R = np.array([v for o in p.imap_unordered(one, jobs) for v in o], float)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "experiments.json").write_text(json.dumps({"columns": ["S", "dropouts", "experiments", "seen_share", "new_community_rms", "interaction_corr"], "rows": np.round(R, 4).tolist()}))
    for S in np.unique(R[:, 0]):
        for d in (0, 1):
            print(f"{int(S):2d} {'dropouts' if d else 'starts  '} | " + "  ".join(f"k={k}: seen {np.nanmean(q[:, 3]):.0%} err {np.nanmedian(q[:, 4]):.2f} corr {np.nanmean(q[:, 5]):.2f}" for k in KS for q in [R[(R[:, 0] == S) & (R[:, 1] == d) & (R[:, 2] == k)]]))
