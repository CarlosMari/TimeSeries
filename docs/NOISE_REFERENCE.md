# Noise-reference study: record of evidence

**Claim under test.** When a generative model is judged against *noisy* reference
trajectories, recurrence statistics can fail a model for not reproducing observation
noise, and this can be misread as a failure to learn the dynamics.

Code: `analysis/noise_reference/`. Results: `results/noise_reference/`.
Data: 780,000 seeded draws from `data_generation/controlled_glv.py`, 121,311 accepted
(97,254 train / 12,080 validation / 11,977 test, split by system). Clean trajectories
are stored; noise is applied afterwards, so every noise level sees the same systems.

## Finished: controls that involve no model (`reference_checks.json`)

DET of the same clean systems (default RQA settings) against noise level:

| Noise | 0 | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|---|---|---|
| DET | 0.987 | 0.863 | 0.807 | 0.701 | 0.614 | 0.516 | 0.381 | 0.294 |

The drop appears in all nine RQA settings tested, but its size depends on them: with
embedding delay 1 it is only 0.970 to 0.872 at 1% noise.

KS distance on DET, 2,000 trajectories per group (0 = same distribution):

| Generator | vs clean | vs 1%-noise reference |
|---|---|---|
| Perfect clean simulator | 0.02 | **0.88** |
| Perfect simulator + 1% noise | 0.87 | 0.03 |
| Wrong: species mixed from different systems | 0.30 | **0.84** |
| Wrong: five times too much noise | 0.98 | **0.38** |
| Wrong: over-smoothed curves | **0.02** | 0.88 |

Two readings, both needed:

1. A noisy reference ranks two wrong generators above a perfect clean one (one of them
   with the 5 SD threshold; see prior work below).
2. A clean reference does not make DET sufficient: it cannot see over-smoothing.
   **Matching clean DET is not evidence that a model learned the dynamics.** That
   needs a check of the equations, such as the GLV refit and re-simulation used here
   (re-simulation within 0.02: clean 99.5%, over-smoothed 64%, mixed species 23%).

The GLV residual alone is also insufficient: an untrained model with nearly flat
output has a small residual. Read it with re-simulation, roughness and distributions.

## Finished: 17 historical checkpoints (`legacy_models.json`)

All six architectures have DET 0.985-0.990; clean GLV has 0.987. KS is 0.04-0.13
against clean and 0.87-0.92 against 1% noise. The species-0 scale bug does not drive
this: on unit-peak curves, where that head has no effect, KS is 0.04-0.11 and
0.84-0.91. The May 2026 "smoothness attractor" is therefore not a demonstrated
defect, and M8 is not a demonstrated cure. By reading 2, DET does not clear them either.

## Running: corrected models at three noise levels

Nine `species_v2` LSTM-VAEs: training noise 0, 1%, 5%, three seeds each, same systems,
architecture and schedule (`run_training.sh`). `evaluate.py` writes `models.json`.
What would count against the claim, fixed before seeing any trained result:

- DET of the decoder mean tracks training noise instead of staying near clean; or
- noise transfer (share of each noise realization that is reproduced) is far from 0; or
- GLV refit and re-simulation are no better than for over-smoothed curves. The
  supported statement is then "noise-free but not dynamically faithful".

**Interim, one of nine runs (1% noise, seed 42).** Do not cite until all nine are in.
DET 0.989; KS 0.09 against clean and 0.91 against its own noisy training distribution.
Noise transfer 0.04 +/- 0.01 (standard error). GLV residual 0.0102, and only 43% of samples
re-simulate within 0.02, below the over-smoothed control (64%). So the first two
criteria are not triggered but the third is: "noise-free but not dynamically faithful".

## Is a high derivative-regression R2 enough? (`r2_check.py`)

The test in `archive/notebooks/data_test.ipynb`: regress d log x_i/dt on all species.

| Curves (2,000 each) | Median R2 | Re-simulates within 0.02 | Fit feasible and stable |
|---|---|---|---|
| Simulator, clean | 1.000 | 99% | 98% |
| Simulator, 1% noise | 0.991 | 95% | 78% |
| Wrong: over-smoothed | 0.995 | 64% | 50% |
| Wrong: mixed species | 0.941 | 23% | 29% |
| Original peak-sorted VAE | 0.985 | 72% | 44% |
| Corrected VAE, 0 noise, seed 42 | 0.886 | 34% | 10% |
| Corrected VAE, 1% noise, seed 42 | 0.900 | 43% | 13% |

A high R2 does not certify GLV dynamics: wrong curves reach 0.94-0.995. The corrected models
contain exact zeros in about 90% of samples (24% for the original; none in GLV), which the log
penalizes; how much of their failure this explains is not yet tested.

## Closest prior work

- Capobianco et al. 2026 (arXiv:2606.24873) already state that a reconstruction can be
  judged more "adequate" than the original system. Their cause is atypical target
  trials, not observation noise, so we cannot claim that general effect as new.
- Ko et al. 2026 (arXiv:2605.14405) train on noisy data and deliberately evaluate on the
  noiseless test set. Using a clean reference is existing good practice, not our idea.
- Thiel et al. 2002 (full text read): noise biases DET severalfold; proposes a threshold of
  at least 5 noise SDs, which nearly restores DET in their examples (3,000-5,000 points).
  They do not compare models. **We tested the remedy** (`threshold_check.json`): it lifts mean
  DET of the 1%-noise reference from 0.60 to 0.89 and correctly rejects the 5%-noise
  generator, but mixed species (0.57) still beat the perfect clean simulator (0.73). At
  10 SD: 0.24 against 0.44. Matched noise scores 0.02-0.03 throughout.

What remains ours, as far as these searches show: measuring how large the misranking is
for recurrence statistics, tracing our own apparent "defect" across six architectures to
it, and showing that the clean reference fixes that error while hiding over-smoothing.

## Limits

One system family, 65 points, simulated data, one noise law. Adding the simulator's
own noise to model output is an oracle diagnostic, not a learned result. That noise
affects RQA, and a threshold remedy, are established (Thiel et al. 2002); the contribution is the consequence
for judging generative models. The literature search is targeted, not systematic.
