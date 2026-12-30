"""Can the GLV simulator hit the latent-control pilot's targets without a VAE? (CPU)

Same nine targets, tolerance, bank size and online budget as
latent_control_feasibility.py. The simulator arm perturbs (r, A, x0) around the
nearest bank systems. Training cost is not included in the VAE's cost.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data_generation.controlled_glv import GLVConfig, GLVParameters, GLVRecord, generate_one
from src.utils.trajectory_controls import summarize_trajectory_controls

CONFIG, TOLERANCE, BANK, FIRST_SEED = GLVConfig(), 0.15, 254, 5_000_000


def simulate(job):
    seed, parent, jitter = job
    start, parameters = time.process_time(), None
    if parent is not None:
        r, A, x0 = parent
        rng = np.random.default_rng(seed)
        B = A + rng.normal(0, jitter, A.shape)
        np.fill_diagonal(B, np.diag(A) * np.exp(rng.normal(0, jitter, len(r))))
        parameters = GLVParameters(r * np.exp(rng.normal(0, jitter, len(r))), B, x0 * np.exp(rng.normal(0, jitter, len(r))))
    g = generate_one(CONFIG, parameter_seed=seed, noise_seed=seed, parameters=parameters)
    seconds = time.process_time() - start
    if not isinstance(g, GLVRecord):
        return seconds, None, None
    s = summarize_trajectory_controls((g.clean / g.clean.max())[None])
    if not (s["valid"] & s["stationary"])[0]:
        return seconds, None, None
    return seconds, (g.parameters.r, g.parameters.A, g.parameters.x0), (np.log1p(s["overshoot_ratio"][0]), s["terminal_level"][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", type=Path, default=ROOT / "results/runs/latent-control-cpu-20261014T225431510533Z")
    ap.add_argument("--out", type=Path, default=ROOT / "results/noise_reference/simulator_control.json")
    a = ap.parse_args()
    pilot = json.loads((a.pilot / "report.json").read_text())
    scale = np.array(list(pilot["control_IQR"].values()))
    with np.load(a.pilot / "samples.npz") as z:
        targets = z["targets_transformed"]
    hit = lambda y, t: (np.abs(y - t) / scale <= TOLERANCE).all(axis=-1)
    error = lambda y, t: np.sqrt((((y - t) / scale) ** 2).mean(axis=1))
    out = {"tolerance_IQR": TOLERANCE, "bank": BANK, "online_budget_per_trial": 64, "repetitions": 3}
    with Pool(8) as pool:
        draws = pool.map(simulate, [(s, None, 0) for s in range(FIRST_SEED, FIRST_SEED + 20_000)], chunksize=50)
        cpu, good = sum(d[0] for d in draws), [d for d in draws if d[1] is not None]
        y = np.array([d[2] for d in good])
        hits = [int(hit(y, t).sum()) for t in targets]
        out["rejection"] = {"draws": len(draws), "hits_per_target": hits,
                            "cpu_seconds_per_hit": [cpu / h if h else None for h in hits]}
        bank, bank_y = [d[1] for d in good[:BANK]], y[:BANK]
        out["local_search"] = []
        for jitter in (.02, .05, .1):
            attained, errors, accepted, seconds = 0, [], [], 0.0
            for k, target in enumerate(targets):
                n = 0
                for rep in range(3):
                    rng = np.random.default_rng([k, rep, round(jitter * 1000)])
                    systems, props = list(bank), bank_y.copy()
                    for _ in range(2):
                        parents = np.argsort(error(props, target))[:8]
                        new = pool.map(simulate, [(int(rng.integers(2 ** 40)), systems[i], jitter)
                                                  for i in rng.choice(parents, 32)], chunksize=4)
                        seconds += sum(d[0] for d in new)
                        new = [d for d in new if d[1] is not None]
                        if new:
                            new_y = np.array([d[2] for d in new])
                            n += int(hit(new_y, target).sum())
                            systems += [d[1] for d in new]
                            props = np.concatenate([props, new_y])
                    e = error(props, target)
                    errors.append(float(e.min()))
                    attained += bool(hit(props[e.argmin()], target))
                accepted.append(n)
            out["local_search"].append({"jitter": jitter, "trials_attained": attained, "trials": 27,
                                        "median_error": float(np.median(errors)), "accepted_of_192": accepted,
                                        "cpu_ms_per_accepted": 1e3 * seconds / max(sum(accepted), 1)})
    # Same quantity for the VAE pilot, from its saved per-trial records.
    vae_hits = sum(t["local_search_plus_bank"]["new_proposals_within_tolerance"] for t in pilot["targets"])
    per_decode = pilot["decoder_wall_seconds"] / pilot["decoder_samples_total"]
    out["vae_pilot"] = {"trials_attained": pilot["local_search_plus_bank"]["target_trials_attained"], "trials": 27,
                        "median_error": pilot["local_search_plus_bank"]["median_normalized_error"],
                        "cpu_ms_per_accepted_excluding_training": 1e3 * per_decode * 27 * 64 / vae_hits}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
