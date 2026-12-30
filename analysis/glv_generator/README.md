# Usable GLV systems at random: cost and a classical solution (2026-12-30)

Random draws per usable system (feasible, stable, bounded run): 3 at S=3, 18 at 5, 115 at 7,
2,808 at 10, 29,972 at 12 (`make_valid.py`).

`slice_mcmc.py` (elliptical slice sampling inside the valid region) closely reproduces the brute-force
statistics at S=7 and S=12, before the bounded-run filter is applied, at roughly 140 and 7
independent systems per core-second. At S=25 it had not converged after 18 s (R-hat 2.58), but nothing suggests it
cannot. **So a neural generator cannot claim that valid systems are otherwise out of reach.** Its case
would have to rest on control, speed at large S, or what it reveals about coexistence.

## Requested behavior without a learned model (`control.py`, 2026-12-30)

Request: exact final mix plus the peak/final ratio of every species (within 20%), taken from valid systems
that settle inside the simulated window, so slow systems are under-represented.

| Species | random guess, matches per draw | gradient search, requests solved | seconds per match |
|---|---|---|---|
| 3 | 8.7e-2 | 24/24 (8 starts) | 0.05 |
| 7 | 4.5e-5 | 24/24 (8 starts) | 0.06 |
| 12 | 0 of 1.8M | 24/24 (8 starts) | 0.11 |
| 25 | 0 of 4.5M | 6/6 (4 starts, 300 iterations) | 4.4 |

At 25 species, 150 iterations with a longer window solved only 1 of 9. Timings were taken under load. **Gradient search is the
bar for a conditional generator.** It returns matches, not a calibrated sample of all matching systems.
