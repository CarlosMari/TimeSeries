"""The field's standard: fit one gLV model per species pool to the tested communities.

Penalized fit by gradient descent through the simulated 48 h, starting from and shrunk toward
typical values. All splits are fitted at once. The penalty is chosen on the dev half only,
which favors this baseline.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from real import load, r2, splits

S = 25
OUT = Path(__file__).resolve().parents[2] / "results/community_icl"


def run(lr_, lk, c, x0, on, lm=None, steps=64, hours=48.):
    r, K = lr_.exp(), lk.exp(); h = hours / steps
    v = x0.clamp(min=1e-12).log()

    def f(v):
        x = torch.where(on, v.clamp(max=2.).exp(), torch.zeros_like(v))
        q = r[:, None] * (1 - torch.einsum("bij,bej->bei", c, x) / K[:, None])
        if lm is not None:  # shared limit on total biomass, same form as in prior.py
            q = torch.where(q > 0, q * (1 - x.sum(-1, keepdim=True) / lm.exp()[:, None, None]).clamp(-1, 1), q)
        return q.clamp(-3, 3)
    for _ in range(steps):  # Heun steps are accurate enough at h = 0.75 h and halve the memory
        a = f(v); v = (v + h / 2 * (a + f(v + h * a))).clamp(-20, 2)
    return torch.where(on, v.exp(), torch.zeros_like(v))


def fit(jobs, lam, iters=400, dev="cuda", limit=False):
    """jobs: list of (context presence, context abundance, query presence). Returns predictions."""
    E, Q = max(len(j[0]) for j in jobs), max(len(j[2]) for j in jobs); B = len(jobs)
    P, Y, W, G = np.zeros((B, E, S), bool), np.zeros((B, E, S)), np.zeros((B, E, 1)), np.zeros((B, Q, S), bool)
    for b, (p, y, q) in enumerate(jobs):
        P[b, :len(p)], Y[b, :len(p)], W[b, :len(p)], G[b, :len(q)] = p, y, 1, q
    t = lambda a: torch.as_tensor(a, device=dev, dtype=torch.bool if a.dtype == bool else torch.float32)
    P, Y, W, G = map(t, (P, Y, W, G))
    inoc = lambda p: p * .0066 / p.sum(-1, keepdim=True).clamp(min=1)
    eye = torch.eye(S, device=dev)
    zr, zk, zc = (torch.zeros(s, device=dev, requires_grad=True) for s in ((B, S), (B, S), (B, S, S)))
    par = lambda: (-1. + .5 * zr, -.7 + .8 * zk, (.6 + .6 * zc) * (1 - eye) + eye)
    zm = torch.zeros(B, device=dev, requires_grad=True); cap = lambda: .4 + .5 * zm if limit else None
    opt = torch.optim.Adam([zr, zk, zc] + [zm] * limit, lr=.05)
    n = (P * W).sum((1, 2))
    for i in range(iters):
        for g in opt.param_groups:
            g["lr"] = .05 * (1 - i / iters) + .002
        x = run(*par(), inoc(P), P & (W > 0), cap())
        l = (((x + 1e-6).sqrt() - (Y + 1e-6).sqrt()) ** 2 * P * W).sum((1, 2)) / .15 ** 2 + lam * ((zr ** 2).sum(1) + (zk ** 2).sum(1) + (zc ** 2).sum((1, 2)) + zm ** 2)
        opt.zero_grad(); (l / n).sum().backward(); opt.step()
    with torch.no_grad():
        return run(*par(), inoc(G), G, cap()).cpu().numpy()


if __name__ == "__main__":
    limit = "--limit" in sys.argv; sys.argv = [v for v in sys.argv if v != "--limit"]
    dev, reps, iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(4)
    Pm, Ym, P, Y = load("dev"); sizes = (0, 10, 25, 50, 100, 200)
    for lam in [float(v) for v in sys.argv[4:]]:
        res, full, t0 = {}, {}, time.time()
        for n in sizes:
            sp = list(splits(len(P), n, reps))
            h = fit([(np.concatenate([Pm, P[t]]), np.concatenate([Ym, Y[t]]), P[q]) for t, q in sp], lam, iters, dev, limit)
            each = [float(r2(h[b][:len(q)], Y[q], P[q])) for b, (t, q) in enumerate(sp)]
            res[n] = round(float(np.mean(each)), 3); full[n] = each
        print(f"gLV fit{' + shared limit' * limit}, penalty {lam:g}:", res, f"{time.time() - t0:.0f} s", flush=True)
        OUT.mkdir(parents=True, exist_ok=True); (OUT / f"glv{'_limit' * limit}_dev_penalty{lam:g}.json").write_text(json.dumps(full))
