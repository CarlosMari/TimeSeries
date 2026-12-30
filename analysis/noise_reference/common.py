"""Shared data and noise handling for the noise-reference study."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATASET = ROOT / "data/controlled/glv_clean_v1.npz"
SIGMAS = (0.0, 0.01, 0.05)


def run_name(sigma, seed):
    return f"nr_lstm_sigma{sigma:g}_seed{seed}"


def load_clean(split, path=DATASET, limit=None):
    with np.load(path) as z:
        return z["clean"][z["split"] == split][:limit].astype(np.float64)


def observed(clean, sigma, seed):
    """Mean-one multiplicative lognormal observation noise (log-sd sigma)."""
    if sigma == 0:
        return clean.copy()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4E4F4953]))
    return clean * rng.lognormal(-0.5 * sigma ** 2, sigma, clean.shape)


def normalize(x):
    """(curves with unit peak, relative species peaks); species order is kept."""
    family = x / x.max(axis=(1, 2), keepdims=True)
    peaks = family.max(axis=2)
    return family / peaks[:, :, None], peaks


def family_units(x):
    return x / x.max(axis=(1, 2), keepdims=True)
