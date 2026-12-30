# In-context prediction of microbial communities (started 2026-12-30)

**Goal.** After testing a few species combinations from a pool, predict untested ones. The model
is trained only on simulated ecosystems (`prior.py`) and reads the real experiments as context.

**Real test.** 761 communities from 25 gut species, start and 48 h (Baranwal et al. 2022, file
`Data/M2_time_series.csv`, repository VenturelliLab/Baranwal_et_al_2022, no license: kept outside
git). Multi-species communities are split into `dev` and `test` halves. **Do not look at `test`
until the model and baselines are final.** The replicate agreement in the related Clark et al.
2021 file is R2 0.85 (all entries of either replicate).

**Bar to beat** (`baselines.py`, dev half, 8 splits, monocultures always given, R2):

| Tested communities | 0 | 10 | 25 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| Species mean / richness | -1.12 | 0.35 | 0.48 | 0.52 | 0.55 | 0.57 |
| Gaussian process | -7.32 | 0.00 | 0.48 | 0.64 | 0.72 | 0.77 |
| Pooled extra trees | -4.43 | 0.38 | 0.58 | 0.66 | 0.72 | 0.77 |
| **gLV fit, penalty 2** (4 splits) | -0.34 | **0.57** | **0.69** | **0.73** | 0.74 | 0.77 |
| gLV fit, penalty 5 (4 splits) | -0.04 | 0.55 | 0.67 | 0.73 | **0.76** | **0.78** |

The gLV fit is the method to beat. Penalties 0.1-30 were tried on the same dev splits.

**Still missing.** A fully trained model; the published LSTM as a baseline; reading
"A foundation model for microbial growth dynamics" (bioRxiv 2025.12.01.691707), a possible overlap.

**Run.** `python train.py --minutes 40 --name proto1` (resumes after a crash, pauses when hot).
