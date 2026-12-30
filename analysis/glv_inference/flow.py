"""Prototype amortized posterior: flow matching over (r, A, x0) given 12 noisy samples.

Tokens: one per species and one per ordered pair, so the network is equivariant to
species order. Every posterior sample is a GLV system and is then simulated.
"""
import argparse, math, time
import numpy as np
import torch
from torch import nn
from task import N, OBS, OUT, SIGMA, error, load, report, simulate, testbed

I, J = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
OFF = I != J


def to_params(r, A, x0):  # -> species (B,7,3), pairs (B,7,7); roughly unit scale
    diag = -A.diagonal(dim1=1, dim2=2)
    return torch.stack([(r.log() - .1) / 1.2, (diag.log() - .1) / 1.2, (x0.log() + 2.9) / 1.2], -1), A.masked_fill(~OFF.to(A.device), 0)


def from_params(s, p):
    A = p.masked_fill(~OFF.to(p.device), 0) - torch.diag_embed((s[..., 1] * 1.2 + .1).clamp(-12, 4).exp())
    return (s[..., 0] * 1.2 + .1).clamp(-12, 4).exp(), A, (s[..., 2] * 1.2 - 2.9).clamp(-14, 2).exp()


class Net(nn.Module):
    def __init__(self, d=128, layers=5, heads=4):
        super().__init__()
        self.obs = nn.Sequential(nn.Linear(2 * len(OBS), d), nn.GELU(), nn.Linear(d, d))
        self.row, self.col = nn.Linear(d, d), nn.Linear(d, d)
        self.sp, self.pair = nn.Linear(3, d), nn.Linear(1, d)
        self.time = nn.Sequential(nn.Linear(32, d), nn.GELU(), nn.Linear(d, d))
        self.kind = nn.Parameter(torch.randn(2, d) * .02)
        # sharing marks: a pair token attends with row/column species identity via random tags
        self.tag_r, self.tag_c = nn.Linear(16, d), nn.Linear(16, d)
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0., "gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.out_s, self.out_p = nn.Linear(d, 3), nn.Linear(d, 1)
        i, j = I[OFF], J[OFF]
        self.register_buffer("i", i); self.register_buffer("j", j)

    def forward(self, s, p, t, y):
        h = self.obs(torch.cat([y.log() / 2 + 1, y], -1))
        tag = torch.randn(len(y), N, 16, device=y.device)  # fresh identity tags keep order-equivariance in law
        f = torch.exp(torch.arange(16, device=y.device) * -.4) * 20 * t[:, None]
        e = self.time(torch.cat([f.sin(), f.cos()], -1))[:, None]
        a = h + self.sp(s) + e + self.kind[0] + self.tag_r(tag) + self.tag_c(tag)
        b = self.row(h)[:, self.i] + self.col(h)[:, self.j] + self.pair(p[:, self.i, self.j, None]) + e + self.kind[1] \
            + self.tag_r(tag)[:, self.i] + self.tag_c(tag)[:, self.j]
        z = self.body(torch.cat([a, b], 1))
        q = torch.zeros_like(p)
        q[:, self.i, self.j] = self.out_p(z[:, N:])[..., 0].to(q.dtype)
        return self.out_s(z[:, :N]).to(s.dtype), q


@torch.no_grad()
@torch.autocast("cuda", torch.bfloat16)
def sample(net, y, k, steps=25):
    y = y.repeat_interleave(k, 0)
    s, p = torch.randn(len(y), N, 3, device=y.device), torch.randn(len(y), N, N, device=y.device).masked_fill(~OFF.to(y.device), 0)
    for i in range(steps):  # midpoint rule
        t = torch.full((len(y),), i / steps, device=y.device)
        a, b = net(s, p, t, y)
        a, b = net(s + a.float() / steps / 2, p + b.float() / steps / 2, t + .5 / steps, y)
        s, p = s + a.float() / steps, p + b.float() / steps
    return from_params(s.float(), p.float())


def evaluate(net, d, k=64):
    y = torch.as_tensor(d["y"], dtype=torch.float32).cuda()
    parts = [[v.double().cpu().numpy() for v in sample(net, c, k)] for c in y.split(50)]
    r, A, x0 = (np.concatenate(v) for v in zip(*parts))
    n = len(y)
    new = simulate(r, A, np.repeat(d["new_x0"], k, 0)).reshape(n, k, N, 65)
    fit = simulate(r, A, x0)[:, :, OBS].reshape(n, k, N, -1)
    chi = np.nan_to_num((((np.log(fit) - np.log(d["y"])[:, None] - SIGMA ** 2 / 2) / SIGMA) ** 2).mean((2, 3)), nan=1e9)
    A = A.reshape(n, k, N, N)
    m = OFF.numpy()
    c = np.corrcoef(A.mean(1)[:, m].ravel(), d["A"][:, m].ravel())[0, 1]
    e = error(np.nanmedian(new, 1), d["truth"])
    report("flow: median of 64 samples", e, f"A corr {c:.2f}")
    lo, hi = np.nanquantile(new, [.05, .95], axis=1)
    print("   90% interval coverage", round(float(((d["truth"] >= lo) & (d["truth"] <= hi)).mean()), 3),
          "| failed sims", round(float(np.isnan(new).any((2, 3)).mean()), 3), "| median misfit (1 = noise level)", round(float(np.median(chi)), 1), flush=True)
    best = np.argsort(chi, 1)[:, :8]
    top = np.take_along_axis(new, best[:, :, None, None], 1)
    e2 = error(np.nanmedian(top, 1), d["truth"])
    report("flow: 8 best-fitting of 64", e2)
    return e, e2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=25); a = ap.parse_args()
    torch.manual_seed(0); d = load("train")
    X, r, A, x0 = (torch.as_tensor(d[k], dtype=torch.float32).cuda() for k in ("clean", "r", "A", "x0"))
    X = X[:, :, torch.as_tensor(OBS)].clamp(min=1e-12)
    S, P = to_params(r, A, x0)
    net = Net().cuda(); ema = Net().cuda(); ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
    val, start, step, run = testbed(100, "validation", 6), time.time(), 0, 0.
    off, next_eval = OFF.cuda(), a.minutes * 60 / 4
    while (el := time.time() - start) < a.minutes * 60:
        for g in opt.param_groups:
            g["lr"] = 3e-4 * min(1, step / 500) * (.5 + .5 * math.cos(math.pi * min(1, el / a.minutes / 60)))
        i = torch.randint(len(X), (512,), device="cuda")
        y = X[i] * torch.exp(torch.randn_like(X[i]) * SIGMA - SIGMA ** 2 / 2)
        s0, p0, t = torch.randn_like(S[i]), torch.randn_like(P[i]).masked_fill(~off, 0), torch.rand(512, device="cuda")
        s = s0 + (S[i] - s0) * t[:, None, None]; p = p0 + (P[i] - p0) * t[:, None, None]
        with torch.autocast("cuda", torch.bfloat16):
            a_, b_ = net(s, p, t, y)
        loss = (((a_ - S[i] + s0) ** 2).sum((1, 2)) + ((b_ - P[i] + p0) ** 2).sum((1, 2))).mean() / 63
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); step += 1
        with torch.no_grad():
            for q, w in zip(ema.parameters(), net.parameters()):
                q.lerp_(w, .001 if step > 2000 else .05)
        run = .99 * run + .01 * loss.item() if step > 1 else loss.item()
        if step % 1000 == 0 or step == 100:
            print(f"step {step} {el / 60:.1f} min loss {run:.4f}", flush=True)
        if el > next_eval:
            evaluate(ema, val); next_eval += a.minutes * 60 / 4
    out = OUT.parents[1] / "model_ckpts/glv_inference"; out.mkdir(parents=True, exist_ok=True)
    torch.save(ema.state_dict(), out / "prototype_flow.pth")
    print("TEST"); e, e2 = evaluate(ema, testbed())
    OUT.mkdir(parents=True, exist_ok=True); np.savez(OUT / "prototype_flow.npz", flow=e, flow_best8=e2)


if __name__ == "__main__":
    main()
