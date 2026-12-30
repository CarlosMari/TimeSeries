"""Does the threshold rule of Thiel et al. (2002), eps >= 5 noise SDs, remove the misranking?

Same groups and noise seeds as reference_checks.py. The noise SD of the species-mean
signal is computed per trajectory for an assumed 1% noise level, and the same rule is
applied to every group, so clean and noisy curves are treated alike.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
from multiprocessing import Pool

from common import ROOT, family_units, load_clean, observed
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ks_2samp
from metrics import cd

RATE_EPS = cd._choose_eps_for_rr  # the default: threshold set by a 0.1 recurrence rate
RULES = ("recurrence_rate_0.1", "eps_5sd", "eps_10sd", "max_of_rate_and_5sd")


def noise_sd(x, sigma=0.01):
    return sigma * np.sqrt((x ** 2).sum(axis=0).mean()) / len(x)


def measure(x):
    """DET and recurrence rate per rule, plus the default threshold in noise SDs."""
    signal, sd = x.mean(axis=0), noise_sd(x)
    rate = RATE_EPS(cd.time_delay_embed(signal, m=cd.RQA_EMBED_DIM, tau=cd.RQA_EMBED_TAU), cd.RQA_RECURRENCE_RATE_TARGET)
    out = []
    try:
        for eps in (rate, 5 * sd, 10 * sd, max(rate, 5 * sd)):
            cd._choose_eps_for_rr = lambda emb, target, eps=eps: eps
            q = cd.rqa_measures(signal)
            out += [q["DET"], q["RR"]]
    finally:
        cd._choose_eps_for_rr = RATE_EPS
    return (*out, rate / sd)


def main():
    clean = load_clean("test")
    a, b, c = clean[:2000], clean[2000:4000], clean[4000:6000]
    rng = np.random.default_rng(7)
    mixed = np.stack([family_units(c)[rng.permutation(len(c)), i] for i in range(7)], axis=1)
    groups = {"ref_clean": a, "ref_noisy_1pct": observed(a, .01, 12), "perfect_dynamics": b,
              "perfect_dynamics_1pct_noise": observed(b, .01, 14), "chimera_species": mixed,
              "wrong_noise_5pct": observed(b, .05, 15), "oversmoothed": gaussian_filter1d(b, 2, axis=2)}
    with Pool(12) as pool:
        v = {k: np.array(pool.map(measure, list(family_units(x)), chunksize=16)) for k, x in groups.items()}
    old = json.loads((ROOT / "results/noise_reference/reference_checks.json").read_text())
    report = {"n_per_group": 2000,
              "default_eps_in_noise_sd": {k: np.quantile(x[:, -1], [.1, .5, .9]).tolist() for k, x in v.items()},
              "share_default_eps_below_5sd": {k: float((x[:, -1] < 5).mean()) for k, x in v.items()}, "rules": {}}
    for i, rule in enumerate(RULES):
        ks = lambda g, r: float(ks_2samp(v[g][:, 2 * i], v[r][:, 2 * i]).statistic)
        report["rules"][rule] = {g: {"DET_mean": float(x[:, 2 * i].mean()), "RR_mean": float(x[:, 2 * i + 1].mean()),
                                     "KS_clean": ks(g, "ref_clean"), "KS_noisy_1pct": ks(g, "ref_noisy_1pct")}
                                 for g, x in v.items()}
    for g in old["generators"]:  # the default rule must reproduce the main table
        if abs(report["rules"][RULES[0]][g]["KS_noisy_1pct"] - old["generators"][g]["ks"]["noisy_1pct"]["DET"]) > 1e-9:
            raise RuntimeError(f"default rule does not reproduce reference_checks.json for {g}")
    (ROOT / "results/noise_reference/threshold_check.json").write_text(json.dumps(report, indent=1) + "\n")
    print({k: np.round(q, 2).tolist() for k, q in report["default_eps_in_noise_sd"].items()})
    print({k: round(q, 3) for k, q in report["share_default_eps_below_5sd"].items()})
    for rule, rows in report["rules"].items():
        print("\n" + rule)
        for g, r in rows.items():
            print(f"  {g:28s}", {k: round(q, 3) for k, q in r.items()})


if __name__ == "__main__":
    main()
