# Paper assessment and draft outline — December 2026

Written 30 Dec 2026 to support Carlos's decision on whether and how to publish the
IIT Comillas LSTM-VAE work after the move to Georgia Tech. It summarizes the
repository; it adds no new results. Nothing here changes code, data, or metrics.
Numbers cited come from [LATENT_CONTROL_PILOT.md](LATENT_CONTROL_PILOT.md) and
`results/legacy/`. Treat both with the caveats in
[SCIENTIFIC_AUDIT.md](SCIENTIFIC_AUDIT.md).

## 1. Verdict

**Not submittable today. One small paper is realistic if a CPU-only gating
experiment comes out well.** The repository has a lot of model and evaluation code,
but no result set yet supports a clean main claim:

| Asset | State | Paper value |
|---|---|---|
| Scale-conditioned LSTM-VAE (30D, 2×256 LSTM, peak-sorted) | Trained; `model_final_30_conditioned.pth` (local, not in git) | Core model of the most promising claim |
| Conditioned vs unconditioned comparison | Legacy: original-scale R² 0.965 vs 0.844; max-value R² 0.971 vs 0.591 | Real, but small as a standalone contribution |
| Latent-target control pilot (CPU) | 27/27 targets reached with local search, versus 8/9 from bank lookup alone; median normalized error 0.014 | **Most promising result**, but only 9 interior targets on one checkpoint, with no simulator baseline |
| 7-architecture comparison (LSTM/Latent-ODE/Transformer/KAN/M8…) | Multiseed legacy results | Affected by the species-0 scale-head bug and a compound OOD shift; do not use as main evidence |
| Chaos / RQA / MMD "3-lens" evaluation | Legacy results | The short-window divergence statistic also comes out positive for noise and periodic signals. Use only in a limitations or caution section |
| `species_v2` scale contract, `controlled_glv.py` simulator | CPU-tested code, never trained | Needed before any claim about unsorted species |

**Bottom line.** The defensible paper is a short one: *target-guided latent
search for controllable generation of GLV-like community trajectories*, with an
honest comparison against simulator sampling. It is not an architecture-comparison
paper or a paper about chaos preservation. If simulator rejection sampling matches
the VAE at comparable cost and diversity, the learned generator adds little. In that
case, write a short technical report or preprint, or stop. Don't add models to rescue
the paper.

Suitable outlets: an ML-for-science workshop (4–6 pages), or a short paper in an
ecological-modelling or informatics journal. Venues and deadlines have not been
checked. Confirm them with the advisors.

## 2. Reviewer risks in the current evidence

1. **No baseline that answers "why not just simulate?"** A GLV simulator with
   rejection on overshoot and tail level is the obvious competitor. It is cheap on
   CPU. It is missing.
2. **Peak-sorted channels are ranks, not species.** The pilot checkpoint sorts
   curves by peak value. Any per-species claim needs the corrected `species_v2`
   model, which requires one GPU training run.
3. **Validity is only an aggregate screen.** The pilot checks community-mean
   stationarity. It does not check that individual species trajectories are
   consistent with *some* GLV system (positive, and fit by GLV parameters r, A).
4. **Diversity and novelty are unmeasured.** Local search might return
   near-duplicates of bank samples, or of training data.
5. **Targets are narrow.** Only the 20/50/80th percentile grid was tested, with no
   extrapolation and no failure curve.
6. **One checkpoint, one seed.** There is no evidence the result generalizes across
   training runs.
7. **Normalization sensitivity.** Decoded family peak ≈ 0.96, not 1, so the
   tail-level target depends on coordinates (noted in the pilot record).
8. **Legacy numbers carry known bugs** (audit §1–5). They can only appear as
   historical context, clearly labeled.

## 3. Missing experiments, in priority order

Each item lists compute and what result would justify continuing. E1–E5 run on CPU
with the existing checkpoint and `controlled_glv.py`. They need the local data and
checkpoints that live in Carlos's main checkout, not in a clean clone.

| # | Experiment | Compute | Answers risk | Go / no-go signal |
|---|---|---|---|---|
| **E1** | **Simulator baseline.** Sample (r, A, x0) from the training prior with `controlled_glv.py`. Reject on the same overshoot/tail targets, tolerances, and validity screen. Report acceptance rate, wall-clock time, and the number of simulations needed to reach each target | CPU, hours | 1 | **Gating.** If the simulator reaches all targets at similar cost and diversity, narrow the claim (see §1) |
| E2 | **Per-species GLV consistency.** Fit r, A to each generated and each held-out real trajectory, by gradient matching on log x or by least-squares ODE fit. Compare residual distributions for real, simulator, VAE-targeted, and VAE-random trajectories | CPU | 3 | VAE residuals within the real-vs-real reference band |
| E3 | **Conditional diversity and novelty.** Measure within-target pairwise distance, nearest-neighbour distance to the training set and to the bank, and coverage. Compare against the E1 simulator acceptances | CPU | 4 | Targeted samples are not near-copies, and their spread is comparable to the simulator's |
| E4 | **Wider, independent target sets.** Use a fresh target grid including the 5th/95th percentiles and the unattainable corners. Plot success rate against target extremity and budget, and report invalid-decode rates | CPU | 5 | Degrades gracefully, with failures reported rather than hidden |
| E5 | **Normalization sensitivity and persisted diagnostic controls.** Re-score pilot targets under explicit peak normalization. Persist the constant, periodic, IID-noise, and clean/noisy simulator control report for the divergence statistic (PLAN §4) | CPU | 7, 8 | Conclusions are unchanged under normalization, and the diagnostic is scoped honestly |
| E6 | **Corrected `species_v2` LSTM-VAE** on a `controlled_glv` dataset. Repeat E1–E4 | GPU, 1 run, then 3 seeds | 2, 6 | Control results hold on unsorted species and across seeds |
| E7 | *(Optional)* Observation-noise variants: calibrated noise, oracle noise, M8 vs matched fixed-variance NLL (PLAN §5) | GPU, ≤ 2 runs | Supporting only | Run only if a reviewer-facing fidelity claim needs it |

**Explicitly out of scope:** KAN, latent-ODE, or direct-regression retraining; the
OOD matrix; new architectures; real-world data. This matches PLAN §1.

**Effort estimate (single researcher):** E1–E5 take about 5–8 focused days on CPU.
E6 takes 1–2 days of work plus GPU queue time. Writing takes 5–8 days. That puts a
workshop-length draft roughly 3–4 focused weeks out, plus advisor turnaround.

## 4. Draft outline (workshop / short-paper length)

**Working title:** *Steering a sequence VAE to request ecological dynamics:
target-guided latent search for Lotka–Volterra community trajectories*

**Abstract (template — fill in only after E1–E4):** Generative models of
ecological time series are usually judged on reconstruction or distributional
similarity. Practitioners, however, often want trajectories with specified
properties. We train a scale-conditioned LSTM-VAE on simulated 7-species GLV
communities. We show that a bank-guided local search in its latent space attains
requested community overshoot and late-time level with [X]% success, and we
compare it against direct simulator rejection sampling on cost, validity, and
diversity. [One sentence on the E1 outcome.] [One sentence on limitations.]

1. **Introduction.** Motivation: scenario generation for microbial or ecological
   communities. Gap: controllability without retraining or conditioning labels.
   Contributions (at most 3): (i) a target-guided latent search protocol with fixed,
   pre-registered tolerances; (ii) an evaluation against a simulator baseline
   covering validity, diversity, and cost; (iii) cautions about common dynamics
   diagnostics on short, noisy series.
2. **Related work.** Sequence VAEs and latent-space optimization or steering;
   generative models for scientific time series; GLV and microbiome modelling;
   evaluation of time-series generators. Build the comparison table from PLAN §4.
   Verify all of `REFERENCES.md` first.
3. **Data.** `controlled_glv.py`: parameter priors (exponential *scale*), time grid,
   noise law, selection on clean trajectories, grouped splits. Family normalization
   and the relative-scale contract (`species_v2`).
4. **Model.** Scale-conditioned LSTM-VAE: architecture, loss, and scale head. Report
   the conditioned-vs-unconditioned ablation briefly; legacy numbers go here only if
   rerun on corrected data.
5. **Target-guided generation.** Property definitions (overshoot, tail level,
   validity screen); the bank / random / local-search arms; budgets; the success
   criterion (≤ 0.15 IQR); the ridge property probe.
6. **Experiments.**
   - 6.1 Attainment versus budget and target extremity (pilot + E4)
   - 6.2 Simulator baseline (E1)
   - 6.3 Validity per species (E2)
   - 6.4 Diversity and novelty (E3)
   - 6.5 Robustness across seeds and corrected species (E6)
7. **Discussion and limitations.** Aggregate rather than per-species control; no
   physical equilibrium guarantee; the normalization dependence (E5); the
   short-window divergence and RQA caveats (audit §3); simulated data only.
8. **Reproducibility statement.** Run-ID provenance under `results/runs/`, plus
   licence, data, and checkpoint release (still to be decided, README §licensing).

**Main figures (at most 4):** (1) schematic of the pipeline and search; (2) the target
grid with attained samples overlaid, VAE versus simulator; (3) success and cost
against budget; (4) per-species GLV-fit residuals, real versus generated.

**Claim-to-evidence table** (fill in for the advisors):

| Claim | Evidence | Status |
|---|---|---|
| Latent search attains requested community properties | Pilot, E4 | Pilot only |
| Targeted samples are GLV-consistent per species | E2 | Missing |
| VAE adds value over simulator sampling | E1, E3 | Missing (gating) |
| Holds with unsorted species and across seeds | E6 | Missing (GPU) |

## 5. Decisions Carlos needs to make

1. **Continue at all?** After the move to Georgia Tech, does Carlos still have
   access to the checkpoints, data, and GPU in his main checkout? Are the two IIT
   advisors still engaged? Without both, the realistic outcome is an arXiv technical
   report built from the pilot plus E1–E3.
2. **Authorship and affiliation.** List IIT Comillas as the affiliation where the
   work was done, and confirm the author order with the advisors.
3. **Run E1 first.** It is cheap, needs no GPU, and decides the framing.
