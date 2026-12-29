"""Run the whole-year study and write results/year.json.

Usage::

    python examples/run_year.py

The study evaluates 20 deterministic streets at six busbar voltages with real
2013 London weather and homes, plus a cloudless-sky bound for three streets.
It uses at most four worker processes and no network access.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from streetsolar.year import (  # noqa: E402
    clear_sky_power,
    solar_power,
    year_summary,
)

STREETS = tuple(range(20))
VOLTAGES = (235.0, 240.18, 242.5, 245.0, 247.5, 250.0)
CLEAR_STREETS = (0, 1, 2)
CLEAR_VOLTAGES = (240.18, 242.5, 245.0, 247.5, 250.0)
SUMMARY_KEYS = (
    "maxv",
    "hours",
    "local",
    "worst",
    "touched",
    "over5",
    "equal",
    "vmin",
)
WORKERS = 4


def _worker(task: tuple[int, float, str]) -> dict[str, object]:
    k, v0, kind = task
    power = (clear_sky_power() if kind == "clear" else solar_power()) * 1000.0
    result = year_summary(k, v0, power=power)
    result["kind"] = kind
    return result


def _summarise(rows: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for key in SUMMARY_KEYS:
        values = np.array([float(row[key]) for row in rows], dtype=float)
        plain = (
            "maxv",
            "local",
            "worst",
            "equal",
            "vmin",
        )
        digits = 6 if key in plain else 6
        output[key] = {
            "median": round(float(np.median(values)), digits),
            "min": round(float(np.min(values)), digits),
            "max": round(float(np.max(values)), digits),
        }
    return output


def _round_entry(row: dict[str, object]) -> dict[str, object]:
    keys = {
        "street",
        "V0",
        "maxv",
        "hours",
        "local",
        "worst",
        "worst_home",
        "touched",
        "over5",
        "equal",
        "vmin",
    }
    cleaned = {key: row[key] for key in row if key in keys}
    cleaned["home_loss_pct"] = [
        round(float(value), 4) for value in row["home_loss_pct"]
    ]
    return cleaned


def main() -> None:
    started = time.perf_counter()
    real_tasks = [
        (k, v0, "real") for v0 in VOLTAGES for k in STREETS
    ]
    clear_tasks = [
        (k, v0, "clear") for v0 in CLEAR_VOLTAGES for k in CLEAR_STREETS
    ]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        real_rows = list(pool.map(_worker, real_tasks))
        clear_rows = list(pool.map(_worker, clear_tasks))

    summary = {
        f"{v0:g}": _summarise(
            [row for row in real_rows if row["V0"] == v0 and row["kind"] == "real"]
        )
        for v0 in VOLTAGES
    }
    cloudless = {
        f"{v0:g}": _summarise(
            [row for row in clear_rows if row["V0"] == v0 and row["kind"] == "clear"]
        )
        for v0 in CLEAR_VOLTAGES
    }
    payload = {
        "meta": {
            "version": "0.2.0",
            "date": "2026-12-29",
            "streets": len(STREETS),
            "voltages": list(VOLTAGES),
            "cloudless_streets": list(CLEAR_STREETS),
            "cloudless_voltages": list(CLEAR_VOLTAGES),
            "workers": WORKERS,
            "note": (
                "All values are model outputs for the packaged 2013 London "
                "homes and weather; percentages are shares of annual solar "
                "energy. Home numbers are 1-based."
            ),
        },
        "summary": summary,
        "cloudless": cloudless,
        "streets": [_round_entry(row) for row in real_rows],
        "cloudless_streets": [_round_entry(row) for row in clear_rows],
    }
    output = REPO_ROOT / "results" / "year.json"
    output.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output}")
    for label, block in (("real", summary), ("clear", cloudless)):
        for voltage, values in block.items():
            print(label, voltage, values, flush=True)
    elapsed = time.perf_counter() - started
    print(f"Elapsed: {elapsed:.1f} s")


if __name__ == "__main__":
    main()
