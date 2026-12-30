# Twins: same behavior, different interactions (started 2026-12-30)

Question: if two GLV communities behave the same, how different can their interactions be?

With the equilibrium x* known, `ln x(t) - ln x(0) = A * integral(x - x*)`: a curve informs each row of A only
along directions in which the community moved. `twins.py` keeps what a curve pins down at 5% error,
redraws the rest from the prior, and checks the twin by simulating the full system. `experiments.py`
repeats this after k experiments. Figures and numbers: `results/glv_twins/`.

Results (30 samples over 15 time units; 150 systems per size). An earlier version used too coarse a time step;
these numbers are from the corrected runs (step 0.0125):

| Species | RMS log difference, same start | new start | one species removed | wrong interaction signs |
|---|---|---|---|---|
| 3 | 0.009 | 0.026 | 0.096 | 10% |
| 7 | 0.020 | 0.221 | 0.598 | 21% |
| 12 | 0.049 | 0.726 | 1.646 | 25% |

With several full-community runs from different starts, about 4 runs pin down 95-100% of the
directions at every size from 3 to 12. Random species drop-outs need about 8.

Limits: x* is treated as known, the error in the integral is ignored (so real experiments will need more),
one prior, and only twins that are feasible and stable are kept (19% of draws at S=12). **At S=25 the
approximation fails:** 1% of draws are valid and their curves do not match, so nothing is claimed there.
The S=25 systems also come from a sampler that had not converged.

## Central claim: predictable without being identifiable

Two GLV laws (r, A) and (r + e, A + D) agree on an observed run iff e + D x(t) = 0 along it. Hence **all laws
consistent with the data agree on a new run iff, for every species present, its states (1, x) lie in the
span of the observed states of runs containing that species.** With noise, membership becomes a leverage.

`predictability.py` (own predicted run only, never the truth; 38-40 systems per row, 24 new runs each).
Rank correlation with the real error, and median error in the safest / riskiest quarter:

| Species, runs seen | sensitivity score | nearest tested start | safest | riskiest |
|---|---|---|---|---|
| 5, 1 | 0.80 | 0.49 | 0.06 | 0.41 |
| 7, 1 | 0.61 | 0.40 | 0.11 | 0.64 |
| 12, 1 | 0.55 | 0.21 | 0.39 | 1.72 |
| 12, 2 | 0.57 | 0.37 | 0.15 | 0.81 |

`../community_icl/predictability_real.py` (dev half, gLV fit with shared limit, constant fixed beforehand):
with predicted size removed the correlation is only 0.24, 0.18, 0.16, 0.13 at 10, 25, 50, 100 tested
communities, positive in every split; nearest tested mix gives 0.00-0.03. **Real but weak.**

Closest prior work (search summaries only): "informativity for prediction" in linear control theory
(arXiv 2604.11726) has the same logic for linear, noise-free systems; gLV structural identifiability
(PMC8292772, PMC12680342). To check: work that uses steady-state samples to map gLV networks.

## Choosing the next experiment (`design.py`)

The run whose PREDICTED course adds the most information, against random choices. Equilibrium unknown, 5% noise,
24 systems per size, integral of x taken as exact, explosive runs discarded for all strategies. Median error on
unseen communities after 3 and 6 runs:

| Species | random, species left out | random, all species | chosen |
|---|---|---|---|
| 5 | 0.025, 0.007 | 0.017, 0.007 | 0.014, 0.003 |
| 7 | 0.059, 0.018 | 0.051, 0.014 | 0.024, 0.008 |
| 10 | 0.201, 0.059 | 0.122, 0.040 | 0.076, 0.023 |
| 12 | 0.217, 0.066 | 0.154, 0.042 | 0.110, 0.035 |

## Exact check (`mcmc_check.py`): not settled

The first MCMC runs had not converged (median R-hat 1.26-1.47), so they neither confirm nor reject the twins.
