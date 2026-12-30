"""Train on simulated ecosystems only. Survives crashes and heat:

- state is written every 5 minutes; rerunning the same command resumes it;
- the card throttles itself; training pauses fully above --hot (--target adds per-step sleeps, off by default). The GPU fell off the bus
  (Xid 79) on 2026-12-30 after hours at 85-87 C. Sleeping does not count as training time.
"""
import argparse, math, os, subprocess, time
from pathlib import Path
import torch
from torch import nn
from model import Net, loss_fn, mean
from prior import batch
from real import evaluate, r2

ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=30); ap.add_argument("--name", default="proto")
ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=6); ap.add_argument("--batch", type=int, default=12)
ap.add_argument("--world", default="full"); ap.add_argument("--target", type=int, default=999); ap.add_argument("--hot", type=int, default=88); ap.add_argument("--cool", type=int, default=78); a = ap.parse_args()
torch.manual_seed(0); torch.set_float32_matmul_precision("high")
net, ema = Net(a.d, a.layers).cuda(), Net(a.d, a.layers).cuda(); ema.load_state_dict(net.state_dict())
opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
out = Path(__file__).resolve().parents[2] / "model_ckpts/community_icl"; out.mkdir(parents=True, exist_ok=True)
el, step, run, ev, T = 0., 0, 0., 1, a.minutes * 60
state = out / f"{a.name}.resume.pth"
if state.exists():
    c = torch.load(state, map_location="cuda", weights_only=True)
    net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"]); el, step, run, ev = c["el"], c["step"], c["run"], c["ev"]
    torch.manual_seed(step); print(f"resumed at step {step}, {el / 60:.1f} min", flush=True)


def temperature():
    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    if not q.isdigit():
        raise SystemExit(f"GPU not responding: {q!r}")
    return int(q)


saved = checked = tick = time.time(); paused = nap = 0.; temp = 0
while el < T:
    now = time.time(); el += min(now - tick, 30); tick = now
    if now - checked > 5:
        checked = now
        temp = temperature()
        nap = min(1., max(0., nap + .01 * (temp - a.target)))  # seconds per step
        if temp >= a.hot:
            while temperature() > a.cool:
                time.sleep(5)
            paused += time.time() - now; tick = checked = time.time()
    if nap:
        torch.cuda.synchronize(); time.sleep(nap); paused += nap; tick += nap
    if now - saved > 300:
        saved = now; tmp = state.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "el": el, "step": step, "run": run, "ev": ev}, tmp); os.replace(tmp, state)
    for g in opt.param_groups:
        g["lr"] = 3e-4 * min(1, step / 300) * (.5 + .5 * math.cos(math.pi * min(1, el / T)))
    nc = int(torch.randint(5, 130, (1,))); P, y = batch(a.batch, nc + 24, world=a.world)
    with torch.autocast("cuda", torch.bfloat16):
        l = net(P, y, nc)
    loss = loss_fn(l, y[:, nc:], P[:, nc:])
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); step += 1
    with torch.no_grad():
        for q, w in zip(ema.parameters(), net.parameters()):
            q.lerp_(w, .002 if step > 1000 else .05)
    run = .99 * run + .01 * loss.item() if step > 1 else loss.item()
    if step % 500 == 0 or step == 50:
        print(f"step {step} {el / 60:.1f} min loss {run:.3f} slept {paused / 60:.1f} min at {temp} C", flush=True)
    if el > ev * T / 6:
        ev += 1; res = evaluate(ema)
        print("  REAL dev R2:", {k: round(sum(v) / len(v), 3) for k, v in res.items()}, flush=True)
        torch.save({"state": ema.state_dict(), "d": a.d, "layers": a.layers, "step": step}, out / f"{a.name}.pth")
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    P, y = batch(24, 125, world=a.world); h = mean(ema(P, y, 101)); print("SIM R2, 101 in context:", round(float(r2(h, y[:, 101:], P[:, 101:])), 3))
res = evaluate(ema); print("FINAL REAL dev R2:", {k: round(sum(v) / len(v), 3) for k, v in res.items()})
torch.save({"state": ema.state_dict(), "d": a.d, "layers": a.layers, "step": step}, out / f"{a.name}.pth")
