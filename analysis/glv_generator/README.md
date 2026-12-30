# Usable GLV systems at random: cost and a classical solution (2026-12-30)

Random draws per usable system (feasible, stable, bounded run): 3 at S=3, 18 at 5, 115 at 7,
2,808 at 10, 29,972 at 12 (`make_valid.py`).

`slice_mcmc.py` (elliptical slice sampling inside the valid region) closely reproduces the brute-force
statistics at S=7 and S=12, before the bounded-run filter is applied, at roughly 140 and 7
independent systems per core-second. At S=25 it had not converged after 18 s (R-hat 2.58), but nothing suggests it
cannot. **So a neural generator cannot claim that valid systems are otherwise out of reach.** Its case
would have to rest on control, speed at large S, or what it reveals about coexistence.
