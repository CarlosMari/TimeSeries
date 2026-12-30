"""How discriminating is the derivative-regression R2 used in archive/notebooks/data_test.ipynb?

For each species, regress d log x_i / dt on all species and average R2 over species.
Applied to simulator data, wrong generators and finished noise-study models. Also
reports whether the integral-form GLV fit has a feasible (all-positive) and stable
equilibrium, which is a separate property from a high R2.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
from multiprocessing import get_context

from common import ROOT, SIGMAS, family_units, load_clean, observed, run_name
from evaluate import decode
import numpy as np
from scipy.ndimage import gaussian_filter1d
from metrics import DT, glv_refit


def r2(x):
    y = np.gradient(np.log(np.maximum(x, 1e-9)), axis=1).T
    design = np.column_stack([np.ones(x.shape[1]), x.T])
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    total = ((y - y.mean(0)) ** 2).sum(0)
    return float(np.mean(1 - (residual ** 2).sum(0) / np.maximum(total, 1e-300)))


def equilibrium(x):
    """(feasible, feasible and stable) for the same integral fit as metrics.glv_refit."""
    x = x / x.max()
    area = np.concatenate([np.zeros((7, 1)), np.cumsum((x[:, 1:] + x[:, :-1]) / 2 * DT, 1)], 1)
    design = np.column_stack([np.arange(x.shape[1]) * DT, area.T, np.ones(x.shape[1])])
    r, A = np.zeros(7), np.zeros((7, 7))
    for i in range(7):
        ok = x[i] > 1e-4 * x[i].max()
        w = ok * x[i] / max(x[i].max(), 1e-300)
        b = np.linalg.lstsq(design * w[:, None], np.log(np.where(ok, x[i], 1.0)) * w, rcond=1e-6)[0]
        r[i], A[i] = b[0], b[1:-1]
    try:
        eq = np.linalg.solve(A, -r)
        feasible = bool(np.isfinite(eq).all() and (eq > 0).all())
        return feasible, feasible and bool((np.linalg.eigvals(eq[:, None] * A).real < 0).all())
    except np.linalg.LinAlgError:
        return False, False


def measure(x):
    return (r2(x), *equilibrium(x), glv_refit(x)[1] < 0.02)


def main():
    clean = load_clean("test")
    b, c = clean[2000:4000], clean[4000:6000]
    rng = np.random.default_rng(7)
    mixed = np.stack([family_units(c)[rng.permutation(len(c)), i] for i in range(7)], axis=1)
    groups = {"simulator_clean": b, "simulator_1pct_noise": observed(b, .01, 14), "simulator_5pct_noise": observed(b, .05, 15),
              "oversmoothed": gaussian_filter1d(b, 2, axis=2), "mixed_species": mixed}
    for sigma in SIGMAS:
        for seed in (42, 123, 2026):
            path = ROOT / "model_ckpts/noise_reference" / f"{run_name(sigma, seed)}.pth"
            if path.exists():
                groups[path.stem] = decode((sigma, seed, path, observed(clean[4000:4100], sigma, 21), clean[4000:4100]))[3]
    # Original checkpoint, trained on peak-sorted data, where the species-0 scale is valid.
    from contextlib import redirect_stdout
    import io
    import torch
    from analysis.evaluate_all_models import adapter_cvae
    with redirect_stdout(io.StringIO()):
        model = adapter_cvae(ROOT / "model_ckpts/model_final_30_conditioned.pth", True, torch.device("cpu"))
    torch.manual_seed(9000)
    with torch.no_grad():
        x, scale = model.generate(2000, torch.device("cpu"))
    groups["original_peak_sorted_vae"] = (x * scale[:, :, None]).numpy().astype(float)
    report = {}
    with get_context("spawn").Pool(12) as pool:
        for name, x in groups.items():
            v = np.array(pool.map(measure, list(family_units(x)), chunksize=16), float)
            report[name] = {"n": len(v), "R2_median": float(np.median(v[:, 0])), "R2_mean": float(v[:, 0].mean()),
                            "share_R2_above_0.9": float((v[:, 0] > .9).mean()), "fit_feasible": float(v[:, 1].mean()),
                            "fit_feasible_and_stable": float(v[:, 2].mean()), "resim_within_0.02": float(v[:, 3].mean()),
                            "contains_exact_zeros": float((x <= 0).any(axis=(1, 2)).mean())}
            print(f"{name:28s}", {k: round(q, 3) for k, q in report[name].items()})
    (ROOT / "results/noise_reference/r2_check.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
