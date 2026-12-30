# Plan: noise-reference paper

Target: a 4-6 page workshop paper, or a short nonlinear-dynamics journal paper. Venues
and deadlines are not checked yet. Previous plan: [archive/docs/PLAN_2026-10.md](archive/docs/PLAN_2026-10.md).

- [x] Simulator baseline for controlled generation. Result: do not lead with that claim.
- [x] Paired clean dataset with grouped splits, rebuilt from seeds.
- [x] Model-free controls, including deliberately wrong generators.
- [x] RQA-setting and noise-level sweep.
- [x] Rescore the 17 historical checkpoints, with and without the faulty scale head.
- [ ] Nine corrected training runs (`analysis/noise_reference/run_training.sh`).
- [ ] `analysis/noise_reference/evaluate.py`; compare with the criteria written in
      [docs/NOISE_REFERENCE.md](docs/NOISE_REFERENCE.md) before the results existed.
- [x] Figures 1 and 2 (`analysis/noise_reference/figures.py`): DET against noise; generators
      against both references.
- [ ] Figure 3: trained models. The script draws it once all nine runs are evaluated.
- [ ] Read Thiel et al. 2002 in full (needs library access) and settle the novelty wording.
- [ ] Literature review (first pass recorded in docs/NOISE_REFERENCE.md): RQA under noise, evaluation of time-series generators, denoising
      in VAEs. Verify every cited entry in `REFERENCES.md` at its source.
- [ ] Advisor checkpoint: claim, evidence table, abstract, author order, affiliation.
- [ ] Draft, then license, data and checkpoint release.

**Stop rule.** If trained models fail the GLV checks, keep the evaluation claim and drop
any statement that VAEs learn clean dynamics. Do not add models to rescue it.
