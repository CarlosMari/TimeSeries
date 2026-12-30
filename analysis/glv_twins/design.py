"""Choosing the next experiment from what the data cannot yet see, against choosing at random.

Each round: from 60 candidate experiments (random starts, half with random species left out) pick the one
whose run, PREDICTED by the current estimate, adds the most information; then run it on the true system.
Equilibrium unknown, 5% noise. The integral of x is taken as exact (idealized). Test: 12 unseen random communities.
"""
import json, sys
from multiprocessing import Pool
import numpy as np
from mcmc_check import T, reference
from experiments import subset
from twins import LOW, DATA, OUT, SIG, rms, run


def one(a):
    S, i, r, A, x0 = a; rng = np.random.default_rng([S, i, 33]); rep = lambda v, n: np.repeat(v[None], n, 0); out = []
    def cand(n, drop=.5):
        s = np.maximum(rng.exponential(.1, (n, S)), 1e-4)
        for q in range(n):
            if rng.random() < drop: s[q] *= subset(rng, S)
        return s
    real = lambda s: run(rep(r, len(s)), rep(A, len(s)), s); test = cand(12, .5); truth = real(test)[0]; first = np.maximum(x0, 1e-4)[None]
    for kind in ("random mixed", "random full starts", "chosen"):
        s = first.copy(); U, I = real(s); Y = U + SIG * rng.normal(size=U.shape)
        for k in range(1, 7):
            on = s > 0; y = Y - np.log(np.where(on, s, 1.))[:, None]; M, C = reference(I, y, on, S, seen=U > LOW)
            p = run(rep(M[:, 0], 12), rep(M[:, 1:], 12), test)[0]; out.append((S, kind, k, np.median(rms(p, truth))))
            if kind == "chosen":
                c = cand(60); u, J = run(rep(M[:, 0], 60), rep(M[:, 1:], 60), c); g = np.zeros(60)
                f = np.concatenate([np.broadcast_to(T[None, :, None], (60, len(T), 1)), J], 2)
                for j in range(S):
                    v = np.linalg.slogdet(np.eye(S + 1) + C[j] @ (f.transpose(0, 2, 1) @ f) / SIG ** 2)[1]; g += v * (c[:, j] > 0)
                g[(u.max((1, 2)) > np.log(15)) | ~np.isfinite(g)] = -1; n = c[[g.argmax()]]
            else:
                n = cand(1, .5 if kind == "random mixed" else 0.)
            u, J = real(n)
            if u.max() > np.log(30):  # explosive runs are discarded for every strategy (stiff, inaccurate steps), but still cost a round
                J, u = J[:, :, :] * 0, u; n = n * 0
            s, U, I, Y = np.concatenate([s, n]), np.concatenate([U, u]), np.concatenate([I, J]), np.concatenate([Y, u + SIG * rng.normal(size=u.shape)])
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]); jobs = []
    for S in (5, 7, 10, 12):
        with np.load(DATA / f"valid_S{S}.npz") as z:
            jobs += [(S, i, *(z[c][i].astype(float) for c in ("r", "A", "x0"))) for i in range(1200, 1200 + n)]
    with Pool(5) as p:
        R = [v for o in p.imap_unordered(one, jobs) for v in o]
    (OUT / "design.json").write_text(json.dumps(R))
    for S in (5, 7, 10, 12):
        for kind in ("random mixed", "random full starts", "chosen"):
            print(f"S={S:2d} {kind:19s} error after 1..6 runs: " + " ".join(f"{np.median([v[3] for v in R if v[0] == S and v[1] == kind and v[2] == k]):.3f}" for k in range(1, 7)))
