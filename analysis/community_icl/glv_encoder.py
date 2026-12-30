"""Experiments -> distribution over GLV parameters -> GLV predictions.

An encoder reads the tested communities and returns a Gaussian over (log r, log K, c, medium limit).
The decoder is the GLV equation itself, so every prediction obeys it. Optionally the parameters are
refined on the same experiments with the encoder's Gaussian as the prior, which replaces the
hand-made shrinkage of glv_baseline.py. Trained on simulated worlds only.
"""
import argparse, json, math, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from model import Block
from prior import S, pools, simulate, subsets, u
from real import load, r2, splits

ROOT = Path(__file__).resolve().parents[2]
LOC = dict(r=(-1., .7), K=(-.8, .8), c=(.4, .9), m=(.4, .5))  # rough scales only


class Encoder(nn.Module):
    def __init__(s, d=128, layers=5, heads=4):
        super().__init__()
        s.inp, s.tag = nn.Linear(5, d), nn.Linear(16, d)
        s.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        s.norm, s.left, s.right = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, d)
        s.sp = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU(), nn.Linear(d, 4))
        s.pair = nn.Sequential(nn.Linear(5 * d + 1, 2 * d), nn.GELU(), nn.Linear(2 * d, 2))
        s.pool = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(s, P, y):
        """P, y: (B,E,S). Returns {name: (mean, log sd)} in standardized units."""
        p = P.float(); k = p.sum(-1, keepdim=True).clamp(min=1)
        x = s.inp(torch.stack([p, y.sqrt(), (y + 1e-3).log() / 3, (1 / k).expand_as(p), y.sum(-1, keepdim=True).sqrt().expand_as(p)], -1))
        x = x + s.tag(torch.randn(len(P), 1, S, 16, device=P.device))
        for b in s.blocks:
            x = b(x, P.shape[1])
        x = s.norm(x); w = p[..., None]; n = w.sum(1).clamp(min=1)
        inside, outside = (x * w).sum(1) / n, (x * (1 - w)).sum(1) / (1 - w).sum(1).clamp(min=1)
        both = torch.einsum("bei,bej->bij", p, p)[..., None]
        prod = torch.einsum("beid,bejd->bijd", s.left(x) * w, s.right(x) * w) / both.clamp(min=1)  # evidence from joint appearances
        a = s.sp(torch.cat([inside, outside, n.log()], -1))
        h = torch.cat([inside, outside], -1)
        c = s.pair(torch.cat([h[:, :, None].expand(-1, -1, S, -1), h[:, None].expand(-1, S, -1, -1), prod, (both + 1).log()], -1))
        m = s.pool(x.mean((1, 2)))
        f = lambda t: (t[..., 0].float(), t[..., 1].float().clamp(-5, 1.5))
        return {"r": f(a[..., :2]), "K": f(a[..., 2:]), "c": f(c), "m": f(m)}


def world_batch(B, E, dev, world):
    r, K, c, shared = pools(B, dev, world); P = subsets(B, E, dev)
    if E > S:
        P[:, :S] = torch.where((torch.rand(B, device=dev) < .7)[:, None, None], torch.eye(S, dtype=torch.bool, device=dev), P[:, :S])
    x = simulate(r, K, c, shared, P * u((B, 1, 1), -6., -4.5, dev).exp() / P.sum(-1, keepdim=True))
    od, fr, fl = u((B, 1, 1), .02, .15, dev), u((B, 1, 1), .05, .4, dev), u((B, 1, 1), 0., .01, dev)
    y = x * (od * torch.randn(B, E, 1, device=dev) + fr * torch.randn_like(x)).exp() + fl * torch.rand_like(x) * P
    z = {"r": r.log(), "K": K.log(), "c": c, "m": shared[:, 0].clamp(max=20).log()}
    return P, torch.nan_to_num(y).clamp(0, 4), {k: (v - LOC[k][0]) / LOC[k][1] for k, v in z.items()}


def nll(out, z):
    off = ~torch.eye(S, dtype=torch.bool, device=z["c"].device); t = 0.
    for k, w in (("r", .2), ("K", .3), ("c", 1.), ("m", .05)):
        m, l = out[k]; e = .5 * ((z[k] - m) * (-l).exp()) ** 2 + l
        t = t + w * (e[:, off] if k == "c" else e).mean()
    return t


def grow(z, x0, on, steps=64, hours=48.):
    """Differentiable GLV with the medium limit; z in standardized units."""
    g = lambda k: z[k] * LOC[k][1] + LOC[k][0]
    r, K, m = g("r").clamp(-5, 1).exp(), g("K").clamp(-6, 1.5).exp(), g("m").clamp(-2, 3).exp()
    eye = torch.eye(S, device=x0.device); c = g("c") * (1 - eye) + eye; h = hours / steps
    v = x0.clamp(min=1e-12).log()

    def f(v):
        x = torch.where(on, v.clamp(max=2.).exp(), torch.zeros_like(v))
        q = r[:, None] * (1 - torch.einsum("bij,bej->bei", c, x) / K[:, None])
        brake = (1 - x.sum(-1, keepdim=True) / m[:, None, None]).clamp(-1, 1)
        return torch.where(q > 0, q * brake, q).clamp(-3, 3)
    for _ in range(steps):
        a = f(v); v = (v + h / 2 * (a + f(v + h * a))).clamp(-20, 2)
    return torch.where(on, v.exp(), torch.zeros_like(v))


def predict_all(enc, jobs, dev, refine=0, weight=1., draws=16):
    """Predictions for a list of same-size jobs: refined point estimate, or mean over parameter draws."""
    t = lambda i, dt: torch.as_tensor(np.stack([j[i][:min(len(q[2]) for q in jobs)] if i == 2 else j[i] for j in jobs]), device=dev, dtype=dt)
    P, Y, Q = t(0, torch.bool), t(1, torch.float32), t(2, torch.bool)
    x0 = lambda p: p * .0066 / p.sum(-1, keepdim=True).clamp(min=1)
    with torch.no_grad():
        outs = [enc(P, Y) for _ in range(4)]
    mu = {k: torch.stack([o[k][0] for o in outs]).mean(0) for k in LOC}; sd = {k: torch.stack([o[k][1] for o in outs]).mean(0).exp() for k in LOC}
    if not refine:
        with torch.no_grad():
            hs = [grow({k: mu[k] + sd[k] * torch.randn_like(sd[k]) for k in LOC}, x0(Q), Q) for _ in range(draws)]
        return torch.stack(hs).mean(0).cpu().numpy()
    e = {k: torch.zeros_like(v, requires_grad=True) for k, v in mu.items()}  # in units of the encoder's sd
    opt = torch.optim.Adam(e.values(), lr=.1); par = lambda: {k: mu[k] + sd[k] * e[k] for k in LOC}
    for i in range(refine):
        opt.param_groups[0]["lr"] = .1 * (1 - i / refine) + .005
        l = (((grow(par(), x0(P), P) + 1e-6).sqrt() - (Y + 1e-6).sqrt()) ** 2 * P).sum((1, 2)) / .12 ** 2 + weight * sum(v.reshape(len(v), -1).pow(2).sum(1) for v in e.values())
        opt.zero_grad(); l.sum().backward(); opt.step()
    with torch.no_grad():
        return grow(par(), x0(Q), Q).cpu().numpy()


def evaluate(enc, dev, reps=8, sizes=(0, 10, 25, 50, 100), settings=((0, 1.), (120, 1.))):
    Pm, Ym, P, Y = load("dev"); out = {}
    for refine, w in settings:
        for n in sizes:
            sp = list(splits(len(P), n, reps))
            h = predict_all(enc, [(np.concatenate([Pm, P[t]]), np.concatenate([Ym, Y[t]]), P[q]) for t, q in sp], dev, refine, w)
            out.setdefault(f"refine{refine}_w{w:g}", {})[n] = [float(r2(h[b], Y[q], P[q])) for b, (t, q) in enumerate(sp)]
    return out


def show(res):
    for k, v in res.items():
        print("  REAL dev", k, {n: round(float(np.mean(x)), 3) for n, x in v.items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--name", default="enc1"); ap.add_argument("--world", default="full")
    ap.add_argument("--reps", type=int, default=8); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=12); a = ap.parse_args()
    dev = a.device; torch.manual_seed(0); torch.set_num_threads(4)
    net, ema = Encoder().to(dev), Encoder().to(dev); ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01); T = a.minutes * 60; start = check = time.time(); step, run, ev = 0, 0., 1
    out = ROOT / f"model_ckpts/community_icl/{a.name}.pth"
    while (el := time.time() - start) < T:
        if dev == "cuda" and time.time() - check > 10:
            check = time.time(); hot = lambda: int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout)
            if hot() >= 88:
                while hot() > 78: time.sleep(5)
        opt.param_groups[0]["lr"] = 3e-4 * min(1, step / 300) * (.5 + .5 * math.cos(math.pi * min(1, el / T)))
        P, y, z = world_batch(a.batch, int(torch.randint(20, 130, (1,))), dev, a.world)
        with torch.autocast(dev, torch.bfloat16):
            o = net(P, y)
        loss = nll(o, z); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); step += 1
        with torch.no_grad():
            for q, w in zip(ema.parameters(), net.parameters()): q.lerp_(w, .002 if step > 1000 else .05)
        run = .99 * run + .01 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0 or step == 20:
            print(f"step {step} {el / 60:.1f} min nll {run:.3f}", flush=True)
        if el > ev * T / 3:
            ev += 1; show(evaluate(ema, dev, 4, (0, 25, 100), ((0, 1.),))); torch.save({"state": ema.state_dict(), "step": step}, out)
    with torch.no_grad():
        P, y, z = world_batch(24, 100, dev, a.world); o = ema(P, y); off = ~torch.eye(S, dtype=torch.bool, device=dev)
        for k in ("r", "K", "c"):
            m, v = (o[k][0][:, off], z[k][:, off]) if k == "c" else (o[k][0], z[k])
            print(f"SIM recovery of {k}: correlation {np.corrcoef(m.cpu().ravel(), v.cpu().ravel())[0, 1]:.2f}")
    res = evaluate(ema, dev, a.reps, settings=((0, 1.), (120, .3), (120, 1.), (120, 3.))); print("FINAL"); show(res)
    torch.save({"state": ema.state_dict(), "step": step}, out); (ROOT / f"results/community_icl/{a.name}_dev.json").write_text(json.dumps(res))
