# Plan

**Main study (since 2026-12-30):** if two GLV communities behave the same, how different can their
interactions be, and when does that matter for prediction? Record: [analysis/glv_twins/README.md](analysis/glv_twins/README.md).

- [x] Twins, predictability criterion, experiment choice, all rerun with a fine time step.
- [ ] Converged MCMC check of the twins at 3, 5 and 7 species.
- [ ] Realistic data: few samples, noisy starts, equilibrium and integral unknown.
- [ ] A learned generator of twins where the linear approximation fails (25 species).
- [ ] Real gut communities ([analysis/community_icl/README.md](analysis/community_icl/README.md)): training-world
      ablations with more seeds, network with GLV inside, published LSTM, then the locked half once.
- [ ] Read the closest prior work in full and settle what is new.

**Fallback:** the noisy-reference paper, drafted in [paper/main.tex](paper/main.tex); evidence in
[docs/NOISE_REFERENCE.md](docs/NOISE_REFERENCE.md). Two of nine planned models were trained; the rest are on hold.

**Dropped:** AI for generating valid or requested GLV systems. Classical samplers and gradient search
already do it ([analysis/glv_generator/README.md](analysis/glv_generator/README.md)).

Previous plan: [archive/docs/PLAN_2026-10.md](archive/docs/PLAN_2026-10.md).
