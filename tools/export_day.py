"""Export the compact four-day study used by the browser day view.

The output ``web/day.json`` holds four representative days of 2013 for street
0 (55 homes, all with a 4 kWp south-facing roof): 48 half-hourly roof powers
in W and 48 x 55 home demands as 10 W integers.  The four days follow fixed
rules: sunniest day, ordinary summer day, hardest day at 245 V, and the day
with the lowest no-solar voltage.  Later rules skip days already chosen.

The file also carries the median whole-year loss figures for the six studied
busbar voltages from ``results/year.json``.  Running the script twice
produces identical bytes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from streetsolar.year import (  # noqa: E402
    HALF_HOURS_PER_YEAR,
    HOMES_IN_STREET,
    solar_power,
    solve_year_flow,
    street_loads,
)

DAYS_PER_YEAR = 365
HALF_HOURS_PER_DAY = 48
SUMMER_FIRST_DAY = 152  # 1 June 2013 (1-based day of year)
SUMMER_LAST_DAY = 243  # 31 August 2013
HARDEST_VOLTAGE_V = 245.0
STREET = 0


def _date(day_index: int) -> str:
    return (dt.date(2013, 1, 1) + dt.timedelta(days=day_index)).isoformat()


def _ordered(scores: np.ndarray, largest_first: bool) -> list[int]:
    """Return day indices 0..364 ordered by score with a stable tie-break."""
    key = -scores if largest_first else scores
    return [int(index) for index in np.argsort(key, kind="stable")]


def choose_days(
    daily_energy: np.ndarray,
    daily_max_voltage: np.ndarray,
    daily_min_no_solar: np.ndarray,
) -> list[tuple[int, str]]:
    """Choose the four days by the fixed rules, skipping earlier choices."""
    chosen: list[tuple[int, str]] = []
    used: set[int] = set()

    def pick(ranking: list[int], name: str) -> None:
        for index in ranking:
            if index not in used:
                used.add(index)
                chosen.append((index, name))
                return
        raise RuntimeError("not enough days for the four rules")

    pick(_ordered(daily_energy, True), "Sunniest day")

    summer = np.arange(SUMMER_FIRST_DAY - 1, SUMMER_LAST_DAY)
    median = float(np.median(daily_energy[summer]))
    summer_distance = np.full(DAYS_PER_YEAR, np.inf, dtype=float)
    summer_distance[summer] = np.abs(daily_energy[summer] - median)
    pick(_ordered(summer_distance, False), "Ordinary summer day")

    pick(_ordered(daily_max_voltage, True), "Hardest day")
    pick(_ordered(daily_min_no_solar, False), "Dark winter day")
    return chosen


def _daily_scores(
    pv_w: np.ndarray, loads_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    daily_energy = pv_w.reshape(DAYS_PER_YEAR, HALF_HOURS_PER_DAY).sum(axis=1)
    available = np.repeat(pv_w[:, None], HOMES_IN_STREET, axis=1)
    all_roofs = np.abs(
        solve_year_flow(available - loads_w, HARDEST_VOLTAGE_V)
    )
    daily_max_voltage = (
        all_roofs.max(axis=1).reshape(DAYS_PER_YEAR, HALF_HOURS_PER_DAY).max(axis=1)
    )
    no_solar = np.abs(solve_year_flow(-loads_w, HARDEST_VOLTAGE_V))
    daily_min_no_solar = (
        no_solar.min(axis=1).reshape(DAYS_PER_YEAR, HALF_HOURS_PER_DAY).min(axis=1)
    )
    return daily_energy, daily_max_voltage, daily_min_no_solar


def _year_medians(year_path: Path) -> dict[str, Any]:
    payload = json.loads(year_path.read_text(encoding="utf-8"))
    medians: dict[str, dict[str, float]] = {}
    for voltage, block in payload["summary"].items():
        medians[str(voltage)] = {
            "local": round(float(block["local"]["median"]), 6),
            "equal": round(float(block["equal"]["median"]), 6),
            "worst": round(float(block["worst"]["median"]), 6),
            "hours": round(float(block["hours"]["median"]), 3),
        }
    return {
        "streets": int(payload["meta"]["streets"]),
        "voltages": [float(value) for value in payload["meta"]["voltages"]],
        "medians": medians,
    }


def build_day(year_path: Path) -> dict[str, Any]:
    """Build the browser payload for the day view."""
    pv_w = solar_power() * 1000.0
    if pv_w.shape != (HALF_HOURS_PER_YEAR,):
        raise ValueError("unexpected solar power shape")
    loads_w = street_loads(STREET)
    if loads_w.shape != (HALF_HOURS_PER_YEAR, HOMES_IN_STREET):
        raise ValueError("unexpected street load shape")
    daily_energy, daily_max_voltage, daily_min_no_solar = _daily_scores(
        pv_w, loads_w
    )
    chosen = choose_days(daily_energy, daily_max_voltage, daily_min_no_solar)

    days: list[dict[str, Any]] = []
    for order, (day_index, name) in enumerate(chosen):
        start = day_index * HALF_HOURS_PER_DAY
        stop = start + HALF_HOURS_PER_DAY
        roof = [round(float(value), 1) for value in pv_w[start:stop]]
        load_10w = [
            [int(value) for value in row]
            for row in np.rint(loads_w[start:stop] / 10.0).astype(int)
        ]
        days.append(
            {
                "id": ("sunniest", "ordinary", "hardest", "dark")[order],
                "date": _date(day_index),
                "name": name,
                "roof_w": roof,
                "load_10w": load_10w,
            }
        )

    return {
        "meta": {
            "description": (
                "Four illustrative days of 2013 for street 0, with all 55 roofs "
                "installed; home demand is stored as 10 W integers."
            ),
            "street": STREET,
            "voltage_limit_v": 253.0,
            "half_hours": HALF_HOURS_PER_DAY,
            "homes": HOMES_IN_STREET,
        },
        "days": days,
        "year": _year_medians(year_path),
        "credits": {
            "homes": (
                "Low Carbon London smart meter data, UK Power Networks, "
                "refactored by S. Tindemans, CC BY 4.0, "
                "https://doi.org/10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd"
            ),
            "weather": (
                "Open-Meteo, ERA5, CC BY 4.0, contains modified Copernicus "
                "Climate Change Service information"
            ),
            "note": (
                "Homes from London, street from a test feeder: not measured together."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--year",
        type=Path,
        default=REPO_ROOT / "results" / "year.json",
        help="whole-year results JSON path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "web" / "day.json",
        help="output JSON path",
    )
    args = parser.parse_args()
    payload = build_day(args.year.expanduser())
    text = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    size = len(text.encode("utf-8"))
    if size >= 120_000:
        raise RuntimeError(f"day.json is {size} bytes, over the 120 KB budget")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    summary = ", ".join(
        f"{day['name']} ({day['date']})" for day in payload["days"]
    )
    print(f"wrote {args.out} ({size} bytes; {summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
