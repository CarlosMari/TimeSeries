"""Rescore the 17 historical checkpoints (6 architectures) against clean and noisy GLV.

These models were trained on the older 1%-noise data and carry the species-0 scale
bug. DET is therefore computed twice: with the model's own species weights, and on
unit-peak curves where the faulty head has no influence. Raw decoder output is used;
the historical extinction threshold is not applied.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
from contextlib import redirect_stdout
import io
import json
from multiprocessing import get_context

from common import ROOT, load_clean, normalize, observed
import numpy as np
from scipy.stats import ks_2samp

KIND = {1: "LSTM", 2: "LSTM (no scale cond.)", 3: "LSTM (stochastic)", 4: "Latent ODE", 5: "Transformer", 6: "KAN"}


def det(signal):
    from analysis.chaos_diagnostics import rqa_measures
    return rqa_measures(signal)["DET"]


def generate(job):
    import torch
    torch.set_num_threads(4)
    with redirect_stdout(io.StringIO()):
        from analysis import evaluate_all_models as e
        k, seed = job
        path, cpu = ROOT / f"model_ckpts/model_{k}_seed{seed}.pth", torch.device("cpu")
        m = {1: lambda: e.adapter_cvae(path, True, cpu), 2: lambda: e.adapter_cvae(path, False, cpu),
             3: lambda: e.adapter_cvae_stochastic(path, cpu), 4: lambda: e.adapter_latent_ode(path, cpu),
             5: lambda: e.adapter_transformer(path, cpu), 6: lambda: e.adapter_kan(path, cpu)}[k]()
        torch.manual_seed(5000 + seed)
        with torch.no_grad():
            x, s = m.generate(1000, cpu)
    return k, seed, x.numpy().astype(float), s.numpy().astype(float)


def main():
    jobs = [(k, s) for k in KIND for s in (42, 123, 2026) if (ROOT / f"model_ckpts/model_{k}_seed{s}.pth").exists()]
    with get_context("spawn").Pool(6) as pool:
        made = pool.map(generate, jobs, chunksize=1)
    clean = load_clean("test")[:2000]
    with get_context("spawn").Pool(12) as pool:
        def dets(curves, scale):
            return [np.array(pool.map(det, list(v), chunksize=32)) for v in
                    ((curves * scale[:, :, None]).mean(1), curves.mean(1))]
        refs = {"clean": dets(*normalize(clean)), "noisy_1pct": dets(*normalize(observed(clean, .01, 12)))}
        rows = []
        for k, seed, x, s in made:
            v = dets(x, s)
            row = {"architecture": KIND[k], "seed": seed, "n": len(x)}
            for i, view in enumerate(("weighted", "unit_peak")):
                row[view] = {"DET_mean": float(v[i].mean()),
                             **{f"KS_vs_{r}": float(ks_2samp(v[i], w[i]).statistic) for r, w in refs.items()}}
            rows.append(row)
            print(row["architecture"], seed, {k2: {a: round(b, 3) for a, b in row[k2].items()} for k2 in ("weighted", "unit_peak")}, flush=True)
    out = {"references": {r: dict(weighted=float(w[0].mean()), unit_peak=float(w[1].mean())) for r, w in refs.items()}, "models": rows}
    print(out["references"])
    path = ROOT / "results/noise_reference/legacy_models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
