# Changelog

All notable changes to this project are documented in this file.

## [0.1.0] - 2026-12-29

### Added

- Phase-domain transfer matrix and batched fixed-point power flow for the IEEE PES
  European Low Voltage Test Feeder (55 homes, 905 segments).
- `safe_anywhere`, `best_choice`, `prove_maximum`, random adoption, violation
  probability, and the linear screening model.
- Deterministic study script (`examples/run_study.py`) and stored
  `results/study.json`.
- Figure script (`examples/make_figures.py`) and three figures in `docs/img/`.
- Optional OpenDSS comparison tool (`tools/check_opendss.py`) and stored
  `results/opendss.json`.
- Browser page: tap houses, presets, random order and what-if settings (`web/`).
- Documentation in `README.md` and `docs/METHOD.md`, tests, CI, and packaging.
