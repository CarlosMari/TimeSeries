# Twins: same behavior, different interactions (started 2026-12-30)

Question: if two GLV communities behave the same, how different can their interactions be?

With the equilibrium x* known, `ln x(t) - ln x(0) = A * integral(x - x*)`: a curve informs each row of A only
along directions in which the community moved. `twins.py` keeps what a curve pins down at 5% error,
redraws the rest from the prior, and checks the twin by simulating the full system. `experiments.py`
repeats this after k experiments. Figures and numbers: `results/glv_twins/`.

First results (30 samples over 15 time units; 200 systems per size):

| Species | RMS log difference, same start | new start | one species removed | wrong interaction signs |
|---|---|---|---|---|
| 3 | 0.009 | 0.029 | 0.094 | 10% |
| 7 | 0.019 | 0.237 | 0.625 | 21% |
| 12 | 0.051 | 0.764 | 1.460 | 24% |

With several full-community runs from different starts, about 4 runs pin down 98-100% of the
directions at every size from 3 to 12. Random species drop-outs need about 8.

Limits: x* is treated as known, the error in the integral is ignored (so real experiments will need more),
one prior, and only twins that are feasible and stable are kept (20% of draws at S=12). **At S=25 the
approximation fails:** 2% of draws are valid and their curves do not match, so nothing is claimed there.
The S=25 systems also come from a sampler that had not converged.

## Central claim: predictable without being identifiable

Two GLV laws (r, A) and (r + e, A + D) agree on an observed run iff e + D x(t) = 0 along it. Hence **all laws
consistent with the data agree on a new run iff, for every species present, its states (1, x) lie in the
span of the observed states of runs containing that species.** With noise, membership becomes a leverage.

`predictability.py` (own predicted run only, never the truth; 58-60 systems per row, 24 new runs each).
Rank correlation with the real error, and median error in the safest / riskiest quarter:

| Species, runs seen | sensitivity score | nearest tested start | safest | riskiest |
|---|---|---|---|---|
| 5, 1 | 0.80 | 0.46 | 0.06 | 0.46 |
| 7, 1 | 0.67 | 0.41 | 0.11 | 0.92 |
| 12, 1 | 0.57 | 0.22 | 0.42 | 1.80 |
| 12, 2 | 0.57 | 0.30 | 0.15 | 0.86 |

`../community_icl/predictability_real.py` (dev half, gLV fit with shared limit, constant fixed beforehand):
with predicted size removed the correlation is only 0.24, 0.18, 0.16, 0.13 at 10, 25, 50, 100 tested
communities, positive in every split; nearest tested mix gives 0.00-0.03. **Real but weak.**

Closest prior work (search summaries only): "informativity for prediction" in linear control theory
(arXiv 2604.11726) has the same logic for linear, noise-free systems; gLV structural identifiability
(PMC8292772, PMC12680342). To check: work that uses steady-state samples to map gLV networks.
