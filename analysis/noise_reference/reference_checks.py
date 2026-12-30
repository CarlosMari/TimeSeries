"""Model-free controls: what does noise in the *reference* do to the verdict?

(1) DET of the same clean systems across noise levels and RQA settings.
(2) Which reference flags deliberately wrong generators, and which flags a perfect one.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
from multiprocessing import Pool

from common import ROOT, family_units, load_clean, observed
import numpy as np
from scipy.ndimage import gaussian_filter1d
from metrics import NAMES, cd, describe_all, distance, summary

OUT = ROOT / "results/noise_reference"
LEVELS = (0, .001, .002, .005, .01, .02, .05, .1)
SETTINGS = [dict(m=3, tau=2, rr=.1, lmin=2)] + [dict(dict(m=3, tau=2, rr=.1, lmin=2), **c) for c in
            ({"m": 1}, {"m": 2}, {"m": 5}, {"tau": 1}, {"tau": 4}, {"rr": .05}, {"rr": .2}, {"lmin": 4})]


def det(job):
    signal, s = job
    cd.RQA_EMBED_DIM, cd.RQA_EMBED_TAU = s["m"], s["tau"]
    cd.RQA_RECURRENCE_RATE_TARGET, cd.RQA_MIN_LINE_LENGTH = s["rr"], s["lmin"]
    return cd.rqa_measures(signal)["DET"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    clean = load_clean("test")
    a, b, c = clean[:2000], clean[2000:4000], clean[4000:6000]
    chimera = np.stack([family_units(c)[rng.permutation(len(c)), i] for i in range(7)], axis=1)
    with Pool(12) as pool:
        sweep = []
        for s in SETTINGS:
            for level in LEVELS:
                signals = observed(a[:400], level, 11).mean(axis=1)
                v = np.array(pool.map(det, [(x, s) for x in signals], chunksize=16))
                sweep.append({**s, "noise": level, "DET_mean": float(v.mean()), "DET_sd": float(v.std(ddof=1)), "n": len(v)})
    # Fresh workers: det() changes module-level RQA settings in its own processes.
    with Pool(12) as pool:
        refs = {"clean": describe_all(pool, a), "noisy_1pct": describe_all(pool, observed(a, .01, 12)),
                "noisy_5pct": describe_all(pool, observed(a, .05, 13))}
        gens = {"perfect_dynamics": b, "perfect_dynamics_1pct_noise": observed(b, .01, 14),
                "oversmoothed": gaussian_filter1d(b, 2, axis=2), "chimera_species": chimera,
                "wrong_noise_5pct": observed(b, .05, 15)}
        gens = {k: describe_all(pool, v) for k, v in gens.items()}
    default = next(r["DET_mean"] for r in sweep if r["noise"] == 0)
    if abs(refs["clean"][:, 0].mean() - default) > 0.02:
        raise RuntimeError("control table and sweep disagree on clean DET; RQA settings leaked")
    # Same table as models: every generator against every reference.
    report = {"statistics": NAMES, "n_per_group": 2000, "sweep": sweep,
              "references": {k: summary(v, rng) for k, v in refs.items()},
              "generators": {g: {"summary": summary(v, rng), "ks": {r: distance(v, w) for r, w in refs.items()}}
                             for g, v in gens.items()}}
    (OUT / "reference_checks.json").write_text(json.dumps(report, indent=1) + "\n")
    for s in SETTINGS:
        print(s, [round(r["DET_mean"], 3) for r in sweep if all(r[k] == s[k] for k in s)])
    for g, r in report["generators"].items():
        for ref, k in r["ks"].items():
            print(f"{g:28s} vs {ref:10s}", {n: round(v, 2) for n, v in k.items()})


if __name__ == "__main__":
    main()
