"""Per-trajectory statistics and comparisons for the noise-reference study."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import ks_2samp

from common import family_units
from analysis import chaos_diagnostics as cd

DT = 20.0 / 64
NAMES = ("DET", "LAM", "L_mean", "divergence", "roughness", "glv_residual", "resim_rmse")


def glv_refit(x):
    """Least-squares integral-form GLV fit to one (species, time) family.

    Returns (peak-weighted RMS log residual, RMSE after re-simulating the fit).
    Points below 1e-4 of a species' peak have zero weight. A failed or divergent
    re-simulation is returned as inf and must be reported, not dropped.
    """
    x = x.astype(float) / x.max()
    n, length = x.shape
    t = np.arange(length) * DT
    area = np.concatenate([np.zeros((n, 1)), np.cumsum((x[:, 1:] + x[:, :-1]) / 2 * DT, 1)], 1)
    design = np.column_stack([t, area.T, np.ones(length)])
    r, A, x0, squared = np.zeros(n), np.zeros((n, n)), np.zeros(n), 0.0
    for i in range(n):
        peak = x[i].max()
        if peak <= 0:
            return np.inf, np.inf
        ok = x[i] > 1e-4 * peak
        w = ok * x[i] / peak
        y = np.log(np.where(ok, x[i], 1.0))
        b = np.linalg.lstsq(design * w[:, None], y * w, rcond=1e-6)[0]
        squared += np.mean(((y - design @ b) * w) ** 2)
        r[i], A[i], x0[i] = b[0], b[1:-1], np.exp(min(b[-1], 50))
    calls = 0

    def rhs(_, u):
        nonlocal calls
        calls += 1
        if calls > 20_000:
            raise RuntimeError("evaluation cap")
        return u * (r + A @ u)

    rmse = np.inf
    try:
        with np.errstate(all="ignore"):
            s = solve_ivp(rhs, (0, t[-1]), x0, t_eval=t, rtol=1e-6, atol=1e-9)
        if s.y.shape == x.shape and np.isfinite(s.y).all():
            rmse = float(np.sqrt(np.mean((s.y - x) ** 2)))
    except (RuntimeError, ValueError):
        pass
    return float(np.sqrt(squared / n)), rmse


def describe(x):
    """All statistics for one family; the scalar signal is the species mean."""
    signal = x.mean(axis=0)
    q = cd.rqa_measures(signal)
    bend = np.diff(x, n=2, axis=1)
    return (q["DET"], q["LAM"], q["L_mean"], cd.rosenstein_lyapunov(signal),
            float(np.sqrt(np.mean(bend ** 2)) / x.max()), *glv_refit(x))


def describe_all(pool, x):
    return np.array(pool.map(describe, list(family_units(x)), chunksize=16))


def summary(values, rng, n_boot=1000):
    out = {}
    for j, name in enumerate(NAMES):
        v = values[:, j]
        ok = np.isfinite(v)
        f = v[ok]
        boot = np.median(f[rng.integers(0, len(f), (n_boot, len(f)))], axis=1)
        mean_boot = f[rng.integers(0, len(f), (n_boot, len(f)))].mean(axis=1)
        out[name] = {"n": len(v), "nonfinite": int((~ok).sum()), "mean": float(f.mean()),
                     "mean_ci95": np.quantile(mean_boot, [.025, .975]).tolist(),
                     "median": float(np.median(f)), "median_ci95": np.quantile(boot, [.025, .975]).tolist()}
    v = values[:, NAMES.index("resim_rmse")]
    out["resim_within_0.02"] = float(np.mean(v < 0.02))  # failures count as misses
    return out


def distance(a, b):
    """KS distances; inf (failed re-simulation) is kept as an extreme value."""
    return {name: float(ks_2samp(np.nan_to_num(a[:, j], nan=1e9, posinf=1e9),
                                 np.nan_to_num(b[:, j], nan=1e9, posinf=1e9)).statistic)
            for j, name in enumerate(NAMES)}
