"""Paired clean GLV dataset for the noise-reference study (CPU, multiprocess).

Only clean trajectories are stored. Observation noise is applied later by
``common.observed``, so every noise level sees exactly the same systems.
Splits are assigned by parameter seed; rejected draws are counted, not hidden.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data_generation.controlled_glv import GLVConfig, GLVRecord, assign_split, generate_one

CONFIG = GLVConfig()
FIRST_SEED = 20_000_000  # disjoint from every seed used in exploratory checks


def run(seed):
    g = generate_one(CONFIG, parameter_seed=seed, noise_seed=seed)
    if not isinstance(g, GLVRecord):
        return seed, g.reason, None
    p = g.parameters
    return seed, "accepted", (g.clean.astype(np.float32), p.r, p.A, p.x0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draws", type=int, default=780_000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=Path, default=ROOT / "data/controlled/glv_clean_v1.npz")
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f"refusing to overwrite {a.out}")
    counts, seeds, rows = Counter(), [], []
    with Pool(a.workers) as pool:
        for n, (seed, reason, row) in enumerate(
                pool.imap(run, range(FIRST_SEED, FIRST_SEED + a.draws), chunksize=200), 1):
            counts[reason] += 1
            if row is not None:
                seeds.append(seed)
                rows.append(row)
            if n % 100_000 == 0:
                print(n, len(rows), flush=True)
    split = np.array([assign_split(s) for s in seeds])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, seeds=np.array(seeds), split=split, clean=np.stack([r[0] for r in rows]),
             r=np.stack([r[1] for r in rows]), A=np.stack([r[2] for r in rows]), x0=np.stack([r[3] for r in rows]))
    meta = {"config": asdict(CONFIG), "first_seed": FIRST_SEED, "draws": a.draws,
            "outcomes": dict(counts), "splits": dict(Counter(split.tolist()))}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
