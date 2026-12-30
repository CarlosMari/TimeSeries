"""How hard is it to get a GLV system with requested behavior, without any learned model?

Request: exact final mix x* and, for every species, the ratio peak / final level. Requests come from
held-out valid systems, so each one is achievable. Setting r = -A x* gives the final mix for free.
  guess:    draw A from the prior, set r = -A x*, keep what is valid and matches
  gradient: start from such draws and descend through the simulated curve
Success: r > 0, A_ii < 0, locally stable, every peak ratio within 20% in the simulated window.
"""
import sys, time
import numpy as np
import torch
from make_valid import OUT

torch.set_num_threads(3)
H, STEPS = .05, 300  # STEPS is set on the command line


def peaks(A, xs, x0):
    """Log peak / final for each species, and the log distance from x* at the end of the window."""
    r = -(A @ xs[..., None])[..., 0]; u = x0.log(); top = u
    f = lambda u: r + (A @ u.clamp(max=5).exp()[..., None])[..., 0]
    for _ in range(STEPS):
        a = f(u).clamp(-60, 60); u = (u + H / 2 * (a + f(u + H * a).clamp(-60, 60))).clamp(-25, 5); top = torch.maximum(top, u)
    return r, top - xs.log(), u - xs.log()


def ok(A, xs, x0, want):
    with torch.no_grad():
        r, p, end = peaks(A, xs, x0)
        good = (r > 0).all(1) & (torch.diagonal(A, dim1=1, dim2=2) < 0).all(1) & torch.isfinite(A).all(2).all(1)
        good &= torch.linalg.eigvals(xs[..., None] * torch.nan_to_num(A)).real.amax(1) < 0
        return good, good & ((p - want).abs() < np.log(1.2)).all(1)


def draw(n, S, g):
    A = torch.randn(n, S, S, generator=g); i = torch.arange(S)
    A[:, i, i] = -torch.empty(n, S).exponential_(.5, generator=g)
    return A


S, targets, starts, iters, STEPS = map(int, sys.argv[1:6]); g = torch.Generator().manual_seed(0)
with np.load(OUT / f"{'slice' if S > 12 else 'valid'}_S{S}.npz") as z:
    r, A, x0 = z["r"].astype(np.float32), z["A"].astype(np.float32), z["x0"].astype(np.float32) if "x0" in z.files else np.random.default_rng(0).exponential(.1, z["r"].shape).astype(np.float32)
A, x0 = torch.tensor(A), torch.tensor(x0).clamp(min=1e-4); xs = torch.linalg.solve(A, -torch.tensor(r)[..., None])[..., 0]
_, want, end = peaks(A, xs, x0); keep = torch.nonzero((end.abs() < .1).all(1) & (want < 3).all(1))[:, 0][:targets]
xs, x0, want = (v[keep].repeat_interleave(starts, 0) for v in (xs, x0, want)); T = len(keep)

n = v = m = 0; t = time.time()
while time.time() - t < 8:
    k = torch.randint(len(xs), (2000,), generator=g); a = draw(2000, S, g); c = -(a @ xs[k][..., None])[..., 0]
    q = torch.nonzero((c > 0).all(1))[:, 0]; n += 2000
    if len(q):
        x, y = ok(a[q], xs[k[q]], x0[k[q]], want[k[q]]); v += int(x.sum()); m += int(y.sum())
B = draw(len(xs), S, g).requires_grad_(); opt = torch.optim.Adam([B], lr=.05); t = time.time()
for _ in range(iters):
    r, p, end = peaks(B, xs, x0)
    l = ((p - want) ** 2).sum(1) + .3 * (end.clamp(-3, 3) ** 2).sum(1) + 10 * (.05 - r).clamp(min=0).pow(2).sum(1) + 10 * (torch.diagonal(B, dim1=1, dim2=2) + .05).clamp(min=0).pow(2).sum(1)
    opt.zero_grad(); l.sum().backward(); B.grad = torch.nan_to_num(B.grad); B.grad /= B.grad.flatten(1).norm(dim=1).clamp(min=1.)[:, None, None]; opt.step()
x, y = ok(B.detach(), xs, x0, want); sec = time.time() - t; o = ~torch.eye(S, dtype=torch.bool)
print(f"S={S:2d} {T} requests | guess: valid {v / n:.1e}, matches {m / n:.1e} of {n} draws | gradient: valid {x.float().mean():.2f}, matches {y.float().mean():.2f}, "
      f"requests solved in {starts} starts {y.view(T, starts).any(1).float().mean():.2f}, {sec / max(int(y.sum()), 1):.2f} s per match | interaction sd {B.detach()[y][:, o].std():.2f} (prior 1)", flush=True)
