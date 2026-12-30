# Plan: shortest path to the paper

Draft: [paper/main.tex](paper/main.tex) (`cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`).
Previous plan: [archive/docs/PLAN_2026-10.md](archive/docs/PLAN_2026-10.md).

- [x] Data, controls, rescoring of old models, figures 1 and 2, first draft.
- [ ] Nine training runs, evaluation and figure 3 (running unattended).
- [ ] Fill the trained-model TODOs in the draft, using the criteria fixed in
      [docs/NOISE_REFERENCE.md](docs/NOISE_REFERENCE.md).
- [x] Read Thiel et al. 2002 and test its threshold remedy (`threshold_check.py`).
- [ ] Carlos and advisors: read the draft; decide authors, affiliation, venue.
- [ ] License, repository link, submission format.

**Out of scope:** more models, more systems, more metrics, controlled generation. Add one
only if a reviewer asks. If trained models fail the GLV check, report that and move on.
