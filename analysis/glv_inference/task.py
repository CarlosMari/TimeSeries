"""Prototype task: 12 noisy samples of one 7-species run -> behavior from a NEW start.

Forecasting the same run is too easy (it settles), so the target is a second run of the
same community from a fresh initial state. Error = RMSE / RMS(true), per system.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OBS = np.round(np.linspace(0, 64, 12)).astype(int)
SIGMA, DT, SUB, N = 0.05, 20.0 / 64, 12, 7
OUT = ROOT / "results/glv_inference"


def load(split):
    with np.load(ROOT / "data/controlled/glv_clean_v1.npz") as z:
        m = z["split"] == split
        return {k: z[k][m].astype(np.float64) for k in ("clean", "r", "A", "x0")}


def simulate(r, A, x0, points=65):
    """Batched RK4 on log-abundance: (B,7),(B,7,7),(B,7) -> (B,7,points); divergence -> nan."""
    h, u = DT / SUB, np.log(x0)
    f = lambda u: r + np.einsum("bij,bj->bi", A, np.exp(np.minimum(u, 7.0)))
    out = [u]
    with np.errstate(all="ignore"):
        for _ in range(points - 1):
            for _ in range(SUB):
                a = f(u); b = f(u + h / 2 * a); c = f(u + h / 2 * b); d = f(u + h * c)
                u = u + h / 6 * (a + 2 * b + 2 * c + d)
            out.append(u)
        x = np.exp(np.stack(out, 2))
    x[~np.isfinite(x).all((1, 2)) | (x.max((1, 2)) > 50)] = np.nan
    return x


def testbed(n=300, split="test", seed=5):
    """First n systems whose second run stays bounded, with noisy samples of the first run."""
    d, rng = load(split), np.random.default_rng(seed)
    d = {k: v[:n * 2] for k, v in d.items()}
    new = rng.exponential(0.1, d["x0"].shape)
    truth = simulate(d["r"], d["A"], new)
    ok = np.flatnonzero(np.nanmax(np.nan_to_num(truth, nan=99.), (1, 2)) < 10)[:n]
    y = d["clean"][:, :, OBS] * rng.lognormal(-SIGMA ** 2 / 2, SIGMA, (len(new), N, len(OBS)))
    return {**{k: v[ok] for k, v in d.items()}, "new_x0": new[ok], "truth": truth[ok], "y": y[ok]}


def error(pred, truth):
    """Per-system normalized error; a failed or runaway prediction counts as 10."""
    e = np.sqrt(np.mean((pred - truth) ** 2, (1, 2))) / np.sqrt(np.mean(truth ** 2, (1, 2)))
    return np.minimum(np.nan_to_num(e, nan=10.0), 10.0)


def report(name, e, extra=""):
    print(f"{name:34s} median {np.median(e):.3f}  mean {e.mean():.3f}  share<0.1 {np.mean(e < .1):.2f}  share<0.25 {np.mean(e < .25):.2f} {extra}", flush=True)
