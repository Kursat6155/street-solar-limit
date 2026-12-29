# Changelog

All notable changes to this project are documented in this file.

## [0.2.0] - 2026-12-29

### Added

- Whole-year 2013 simulation for 55 London homes on the test feeder with real
  half-hourly demand, hourly ERA5 weather, a cloudless-sky bound, local
  inverter trimming, and an equal-cut fairness rule.
- Public functions `solar_power`, `clear_sky_power`, `street_loads`,
  `trim_local`, `trim_equal`, and `year_summary` in `streetsolar.year`.
- Deterministic study script `examples/run_year.py` and stored
  `results/year.json` for 20 streets at six busbar voltages plus cloudless
  bounds for three streets.
- Figure script `examples/make_year_figures.py` and figures
  `docs/img/year_loss.png` and `docs/img/year_fairness.png`.
- Packaged data `homes.npz` and `weather.npz` with sources, licences, and
  changes documented in `data/README.md`, plus whole-year tests.
- Browser day view with four representative days of 2013, three inverter rules, a voltage chart, and per-home loss bars.

### Changed

- README gains a whole-year section and two figures; `docs/METHOD.md` adds the
  weather-to-power model, trimming complementarity, uniqueness, equal cut,
  validation, limits, and two exercises.
- Package version is 0.2.0.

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
