# Project status

**December 2026.** Entry point for the current science. Earlier status pages:
[October 2026](archive/docs/PROJECT_2026-10.md), [May 2026](archive/docs/PROJECT_2026-05.md).

## The paper

**Question.** Does judging a generative model of dynamics against noisy reference data
make a model that outputs clean trajectories look broken?

**Contribution.** A controlled demonstration, with known clean truth, that recurrence
statistics computed against noisy references can rank wrong generators above a perfect
one; that this explains an apparent failure shared by six VAE architectures; and a
practical protocol: compare with matched noise, and check the equations separately.

Numbers, controls and limits: [docs/NOISE_REFERENCE.md](docs/NOISE_REFERENCE.md).

## Evidence status

| Evidence | Status |
|---|---|
| Model-free controls and RQA-setting sweep | Done |
| Rescoring of 17 historical checkpoints | Done |
| Corrected LSTM-VAEs at 0, 1%, 5% training noise (9 runs) | Training; the first finished run fails the GLV check |
| Literature review | First pass; Thiel et al. 2002 still to be read in full |

## Superseded claims: do not reuse

- *"Smoothness attractor" defect of VAEs* and *M8 as its cure*: clean GLV has the same
  DET as the models that were called defective.
- *Controlled generation as the main paper*: the simulator with the same local search
  also reaches 27/27 targets at similar cost
  (`results/noise_reference/simulator_control.json`).
- *Chaos preservation*: the short-window divergence statistic is noise-sensitive and is
  not a Lyapunov exponent. See [the audit](docs/SCIENTIFIC_AUDIT.md).

## Working agreements

1. Keep reorganization separate from changes in scientific behavior.
2. Preserve old results, checkpoints and figures; do not overwrite them.
3. Identify experiments by configuration and provenance, not by names like `FINAL`.
4. Add regression tests before changing shared model or simulator assumptions.
5. No new architectures. No GPU runs beyond the nine unless a reviewer-facing claim needs them.
6. Carlos implements, analyzes and drafts; the two advisors review at checkpoints.

## Navigation

[PLAN.md](PLAN.md) · [REFERENCES.md](REFERENCES.md) · [Reproducing](docs/REPRODUCING.md) ·
[Scale contract](docs/CORRECTED_SCALE_CONTRACT.md) · [Cleanup record](docs/CLEANUP.md)
