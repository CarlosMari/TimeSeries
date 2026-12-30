"""Train one corrected (species_v2) LSTM-VAE at a chosen observation-noise level.

Same architecture, loss and schedule as train_pivot.py's 500-epoch runs. The only
engineering difference is that data stay on the GPU and evaluation is lighter.
The validation split is used for monitoring only; the last epoch is always kept.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
import random
import time

from common import ROOT, SIGMAS, load_clean, normalize, observed, run_name
import numpy as np
import torch

with redirect_stdout(io.StringIO()):
    from train_cvae import vae_loss
from src.models.cvae import LSTM_VAE
from src.models.scale_contract import SPECIES_SCALE_CONTRACT, validate_dataset_scale_contract
from src.utils.checkpoints import make_checkpoint, write_checkpoint_payload

CONFIG = {"n_curves": 7, "seq_len": 65, "latent_dim": 30, "rnn_hidden_size": 256, "rnn_num_layers": 2,
          "scale_prediction_mode": "log", "use_scale_conditioning": True,
          "scale_contract": SPECIES_SCALE_CONTRACT, "scale_log_floor": 1e-8}
HP = {"lr": 1e-4, "batch_size": 1000, "beta_max": 2e-4, "lambda_max_val": 0.5,
      "warmup_fraction": 0.15, "tf_decay_fraction": 0.4, "tf_final": 0.025}
NOISE_SEED = {"train": 101, "validation": 102}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sigma", type=float, required=True, choices=SIGMAS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--benchmark", type=int, default=0, help="run N free-running steps, save nothing")
    a = ap.parse_args()
    out = ROOT / "model_ckpts/noise_reference" / f"{run_name(a.sigma, a.seed)}.pth"
    if out.exists() and not a.benchmark:
        ap.error(f"refusing to overwrite {out}")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    data = {}
    for split in ("train", "validation"):
        curves, peaks = normalize(observed(load_clean(split, limit=a.limit), a.sigma, NOISE_SEED[split]))
        curves, peaks = (torch.as_tensor(v, dtype=torch.float32) for v in (curves, peaks))
        validate_dataset_scale_contract(peaks, SPECIES_SCALE_CONTRACT, sort_applied=False,
                                        n_curves=7, normalized_curves=curves)
        data[split] = curves.cuda(), peaks.cuda()
    X, M = data["train"]
    with redirect_stdout(io.StringIO()):
        model = LSTM_VAE(CONFIG).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"])
    scaler = torch.amp.GradScaler("cuda")
    bs, warm, decay = HP["batch_size"], max(1, HP["warmup_fraction"] * a.epochs), max(1, HP["tf_decay_fraction"] * a.epochs)
    meta = {"sigma": a.sigma, "seed": a.seed, "epochs": a.epochs, "n_train": len(X), "hyperparameters": HP,
            "dataset": "glv_clean_v1", "noise_seed": NOISE_SEED}

    def loss_on(x, m, tf, beta):
        pred, mu, lv, scale, raw = model(x, m, teacher_forcing_ratio=tf)
        return vae_loss(pred, x, mu, lv, scale, m, beta, HP["lambda_max_val"], scale_contract=SPECIES_SCALE_CONTRACT,
                        max_vals_pred_transformed=raw, scale_log_floor=CONFIG["scale_log_floor"])

    start, steps, history = time.time(), 0, []
    for epoch in range(a.epochs):
        model.train()
        tf = max(HP["tf_final"], 1 - (1 - HP["tf_final"]) * epoch / decay)
        beta = min(HP["beta_max"], HP["beta_max"] * epoch / warm)
        if a.benchmark:
            tf = HP["tf_final"]
        total = torch.zeros(4, device="cuda")
        batches = torch.randperm(len(X), device="cuda").split(bs)
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                parts = loss_on(X[idx], M[idx], tf, beta)
            scaler.scale(parts[0]).backward()
            scaler.step(opt)
            scaler.update()
            total += torch.stack([p.detach().float() for p in parts])
            steps += 1
            if a.benchmark and steps >= a.benchmark:
                torch.cuda.synchronize()
                print(f"{1e3 * (time.time() - start) / steps:.1f} ms/step", flush=True)
                return
        train = (total / len(batches)).tolist()
        if not np.isfinite(train).all():
            raise RuntimeError(f"non-finite loss at epoch {epoch}")
        if epoch % 20 == 0 or epoch == a.epochs - 1:
            model.eval()
            vx, vm = data["validation"]
            with torch.no_grad():
                val = torch.stack([torch.stack(list(loss_on(x, m, 0, beta))) for x, m in
                                   zip(vx.split(bs), vm.split(bs))]).mean(0).tolist()
            history.append({"epoch": epoch, "train": train, "validation": val})
            print(json.dumps({"epoch": epoch, "min": round((time.time() - start) / 60, 1),
                              "train_recon": train[1], "val_recon": val[1], "val_kl": val[2], "val_scale": val[3]}), flush=True)
            write_checkpoint_payload(out.with_suffix(".progress.pth"),
                                     make_checkpoint(model, {**meta, "epoch_completed": epoch + 1}), overwrite=True)
    write_checkpoint_payload(out, make_checkpoint(model, {**meta, "epoch_completed": a.epochs, "history": history}))
    out.with_suffix(".progress.pth").unlink()
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
