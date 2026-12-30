# Generative Models of Generalized Lotka–Volterra Time Series

Research code for reconstructing and generating 7-species, 65-step ecological
trajectories. The repository contains LSTM, latent-ODE, Transformer, and KAN VAE
variants, an experimental GLV-regression baseline, and distributional diagnostics.

**Status, December 2026.** The project is now one short paper: judging a generative
model against *noisy* reference trajectories can make a generator of clean dynamics
look broken. Evidence and limits are in [docs/NOISE_REFERENCE.md](docs/NOISE_REFERENCE.md).
Older results under `results/legacy/` are historical, not a validated benchmark.

## Start here

- [PROJECT.md](PROJECT.md): current scope and evidence status.
- [PLAN.md](PLAN.md): what is left before submission.
- [analysis/glv_twins/README.md](analysis/glv_twins/README.md): the main study.
- [docs/NOISE_REFERENCE.md](docs/NOISE_REFERENCE.md): the noisy-reference study (fallback paper).
- [docs/SCIENTIFIC_AUDIT.md](docs/SCIENTIFIC_AUDIT.md): concrete scientific blockers.
- [docs/LATENT_CONTROL_PILOT.md](docs/LATENT_CONTROL_PILOT.md): CPU-only retry of the
  original controlled-generation objective, with results and limitations.
- [docs/REPRODUCING.md](docs/REPRODUCING.md): environment, safe checks, and explicit
  historical reproduction commands.
- [docs/CLEANUP.md](docs/CLEANUP.md): what moved, what was preserved, and why.
- [results/README.md](results/README.md): result families and provenance limitations.

## Safe checks (no training or artifact regeneration)

Maintenance tools use the standard library. The test suite skips optional
numerical checks when dependencies are absent; all checks run without CUDA or
local research data:

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
python3 scripts/check_archive.py
python3 scripts/run_legacy.py --list
python3 scripts/catalog_artifacts.py --output results/manifest.json
python3 scripts/catalog_artifacts.py --output results/manifest.json --check
```

To include tiny scientific fixture tests using the numerical environment, with
CUDA hidden and CPU threads capped:

```bash
TimeSeries/bin/python scripts/run_cpu_checks.py
```

The catalog command inventories existing artifacts; it does not load pickle files,
load checkpoints, run models, or recompute scientific metrics. Paths and filenames
can suggest provenance but cannot prove it.

## Layout

| Path | Purpose |
|---|---|
| `train_*.py` | Existing training entry points; CUDA required by current configuration |
| `src/models/`, `src/utils/` | Model implementations and shared configuration |
| `data_generation/` | Simulator and preprocessing; ID/OOD differences remain under audit |
| `analysis/glv_twins/` | **Main study**: same behavior, different interactions |
| `analysis/community_icl/` | Prediction of real gut communities |
| `analysis/glv_generator/`, `analysis/glv_inference/` | Supporting experiments |
| `analysis/noise_reference/` | Noisy-reference study: dataset, training, controls, evaluation |
| `analysis/` (other files) | Earlier evaluation and figure code |
| `scripts/` | Maintenance tools and historical training queues |
| `configs/` | Proposed controlled-study contract; not an executable training schedule |
| `tests/` | Lightweight automated tests plus separately named legacy checks |
| `results/` | Artifact catalog and result-family documentation |
| `results/glv_twins/`, `results/community_icl/`, `results/noise_reference/` | Metrics per study |
| `results/legacy/` | Historical metrics and generated summaries; active legacy scripts use these paths |
| `data/`, `model_ckpts/` | Local datasets and checkpoints; not supplied by a clean clone |
| `archive/` | Preserved historical documentation, exploratory scripts, notebooks, all earlier figures, and paper fragments |

New corrected experiments should use a unique `results/runs/<run-id>/` directory
with configuration and provenance, not overwrite legacy metrics.

Historical exploratory scripts run through `scripts/run_legacy.py`; see
[archive/README.md](archive/README.md) before executing anything. They may overwrite
old outputs, use synthetic demonstrations, or depend on missing local artifacts.

## Environment and licensing

Use `requirements.txt` for the numerical/training pipeline and
`requirements-exploration.txt` for optional exploratory tools. The original broad
environment snapshot is preserved under `archive/environment/`.

A distribution license has not yet been selected. Resolve licensing, vendored-code
attribution, and dataset/checkpoint availability before a public research release.
