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
