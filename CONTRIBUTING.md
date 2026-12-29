# Contributing

Thank you for considering a contribution to `street-solar-limit`.

1. Open an issue or describe the change clearly before a large pull request.
2. Keep the public language professional English, with SI units and consistent terms.
3. Do not add invented data, statistics, users, or results. Any illustrative data
   must be labelled as illustrative.
4. Install the development extras with `pip install -e ".[study,dev]"`.
5. Run `ruff check .` and `pytest -q` before submitting.
6. If you change the model or parameters, regenerate `results/study.json` with
   `python examples/run_study.py`, then regenerate the figures with
   `python examples/make_figures.py`, and include both in the pull request.
7. The OpenDSS check is optional. If you change the power flow, run
   `OPENDSS_PYTHON=/path/to/python python tools/check_opendss.py` in an environment
   that also has `opendssdirect`, and update `results/opendss.json` if needed.

Please report bugs and feature requests through the GitHub issue templates.
