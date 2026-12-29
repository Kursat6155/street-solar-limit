# Data files

The repository ships two NumPy archives in `data/` and an identical copy in
`src/streetsolar/data/` so the installed package carries its own data. Both
files cover London in 2013 at half-hour resolution: 17,520 intervals, GMT,
starting at 00:00 on 1 January.

## `homes.npz`: household electricity demand

* Key `power_10w`, `uint16`, shape `(220, 17520)`: one row per home and one
  column per half hour, in units of 0.01 kW (10 W).
* Source: Low Carbon London smart meter data, UK Power Networks, refactored by
  S. Tindemans, licensed CC BY 4.0,
  <https://doi.org/10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd>.
* Changes: 220 homes were drawn at random without replacement from the 3,676
  complete homes with `numpy.random.default_rng(2013).choice(..., 220,
  replace=False)` and stored in increasing original order. Loads were rounded
  to 0.01 kW and written as `uint16` half-hour means. Before the draw, homes
  with many gaps or almost no use were removed (3,676 of 4,443 remain), small
  gaps were interpolated and kWh per half hour was converted to kW. The meter
  numbers of the source are not included.

## `weather.npz`: hourly weather

* Keys: `ghi` (global horizontal irradiance, W/m2, `uint16`), `dhi` (diffuse
  horizontal irradiance, W/m2, `uint16`), `dni` (direct normal irradiance,
  0.1 W/m2, `uint16`), and `temp` (air temperature at 2 m, 0.1 degrees C,
  `int16`). Each array has shape `(8760,)`, one value per hour of 2013.
* Source: Open-Meteo historical weather API, ERA5 reanalysis, London
  (51.507 N, 0.128 W), licensed CC BY 4.0, <https://open-meteo.com/>.
* Attribution: Contains modified Copernicus Climate Change Service
  information; neither the European Commission nor ECMWF is responsible for
  any use of it.
* Changes: four hourly variables were extracted for 2013, rounded to the
  integer precision noted above, and stored as a compressed NumPy archive.
  Radiation at stamp `h` is the mean over the hour before `h`, so the hour
  from `k` to `k+1` uses stamp `k+1`; the last hour repeats the last stamp.

The scripts in `examples/` and the tests read these files directly; the copies
in `data/` and `src/streetsolar/data/` are byte-identical.
