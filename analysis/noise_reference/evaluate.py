"""Evaluate the noise-level models against clean and noisy references (CPU).

Generation: prior samples, decoder mean, no post-processing; also with the
simulator-known noise law added (an oracle diagnostic, not a learned result).
Reconstruction: paired clean truth lets us measure how much of each noise
realization the model reproduces (noise_transfer: 1 = copied, 0 = ignored).
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
import argparse
from contextlib import redirect_stdout
import io
import json
from multiprocessing import get_context

from common import ROOT, SIGMAS, load_clean, normalize, observed, run_name
import numpy as np
from metrics import describe_all, distance, summary

N = 2000


def decode(job):
    import torch
    from src.models.cvae import LSTM_VAE
    from src.utils.checkpoints import unpack_checkpoint
    torch.set_num_threads(4)
    sigma, seed, path, noisy, clean = job
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config, state = unpack_checkpoint(payload, expected_architecture="LSTM_VAE")
    with redirect_stdout(io.StringIO()):
        model = LSTM_VAE(config).eval()
    model.load_state_dict(state)
    torch.manual_seed(9000 + seed)
    generated, scale = model.generate(N, torch.device("cpu"))
    generated = (generated * scale[:, :, None]).numpy().astype(float)
    x, peaks = normalize(noisy)
    with torch.no_grad():  # posterior mean -> decoder mean
        tx, tm = (torch.as_tensor(v, dtype=torch.float32) for v in (x, peaks))
        _, (h, _) = model.encoder_rnn(tx.permute(0, 2, 1))
        h = h.permute(1, 0, 2).reshape(len(tx), -1)
        mu = model.fc_mu(torch.cat([model.shape_projector(h), model.scale_encoder(tm)], 1))
        recon = model.decode(mu)[0].numpy().astype(float)
    truth = clean / noisy.max(axis=2, keepdims=True)  # clean curve in the model's own units
    noise, error = x - truth, recon - truth
    r = {"recon_R2_vs_input": float(1 - ((recon - x) ** 2).sum() / ((x - x.mean()) ** 2).sum()),
         "rmse_recon_vs_clean": float(np.sqrt((error ** 2).mean())),
         "rmse_input_vs_clean": float(np.sqrt((noise ** 2).mean()))}
    if sigma > 0:
        per = (error * noise).sum(axis=(1, 2)) / (noise ** 2).sum(axis=(1, 2))
        r["noise_transfer"] = float((error * noise).sum() / (noise ** 2).sum())
        r["noise_transfer_se"] = float(per.std(ddof=1) / np.sqrt(len(per)))
    return sigma, seed, payload["training_metadata"]["epoch_completed"], generated, r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial", action="store_true", help="also smoke-test progress checkpoints; writes no result")
    a = ap.parse_args()
    clean = load_clean("test")
    ref, paired = clean[:N], clean[4000:4000 + N]
    jobs = []
    for sigma in SIGMAS:
        for seed in (42, 123, 2026):
            path = ROOT / "model_ckpts/noise_reference" / f"{run_name(sigma, seed)}.pth"
            if a.partial and not path.exists():
                path = path.with_suffix(".progress.pth")
            if path.exists():
                jobs.append((sigma, seed, path, observed(paired, sigma, 21), paired))
    if not jobs:
        raise SystemExit("no checkpoints yet")
    rng = np.random.default_rng(3)
    with get_context("spawn").Pool(min(4, len(jobs))) as pool:
        decoded = pool.map(decode, jobs, chunksize=1)
    with get_context("spawn").Pool(12) as pool:
        refs = {s: describe_all(pool, observed(ref, s, 12)) for s in SIGMAS}
        rows = []
        for sigma, seed, epochs, x, recon in decoded:
            row = {"train_sigma": sigma, "seed": seed, "epochs": epochs, "reconstruction": recon,
                   "exact_zero_fraction": float((x <= 0).any(axis=(1, 2)).mean())}
            outputs = {"mean": x}
            if sigma > 0:
                outputs["plus_oracle_noise"] = observed(x, sigma, 31)
            for name, v in outputs.items():
                d = describe_all(pool, v)
                row[name] = {"summary": summary(d, rng), "ks": {f"sigma{s:g}": distance(d, r) for s, r in refs.items()}}
            rows.append(row)
            m = row["mean"]
            print(f"train sigma {sigma:g} seed {seed} ep {epochs}: DET {m['summary']['DET']['mean']:.3f} "
                  f"KS(DET) clean {m['ks']['sigma0']['DET']:.2f} / own-noise {m['ks'][f'sigma{sigma:g}']['DET']:.2f} | "
                  f"GLV resid {m['summary']['glv_residual']['median']:.4f} resim<.02 {m['summary']['resim_within_0.02']:.2f} | "
                  f"rough {m['summary']['roughness']['median']:.4f} | {recon}", flush=True)
    for s, r in refs.items():
        q = summary(r, rng)
        print(f"reference sigma {s:g}: DET {q['DET']['mean']:.3f} GLV resid {q['glv_residual']['median']:.4f} "
              f"resim<.02 {q['resim_within_0.02']:.2f} rough {q['roughness']['median']:.4f}")
    if not a.partial:
        out = {"n_per_group": N, "references": {f"sigma{s:g}": summary(r, rng) for s, r in refs.items()}, "models": rows}
        (ROOT / "results/noise_reference/models.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
