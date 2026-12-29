"""Write reference results for the JavaScript day model.

The cases cover the hardest day at 245 V and 250 V with local trimming and
equal cut, plus no trimming at 235 V.  Each case stores trimmed power per
half hour and home, highest and lowest voltage, energy totals, and per-home
loss percentages.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from streetsolar.year import (  # noqa: E402
    LIMIT_V,
    solve_year_flow,
    trim_equal,
    trim_local,
)

STREET = 0
TRIM_THRESHOLD_W = 0.05


def _round_list(values: np.ndarray, digits: int = 6) -> list[Any]:
    return [round(float(value), digits) for value in np.asarray(values).ravel()]


def build_fixture(day_path: Path) -> dict[str, Any]:
    payload = json.loads(day_path.read_text(encoding="utf-8"))
    day = next(item for item in payload["days"] if item["id"] == "hardest")
    roof_w = np.asarray(day["roof_w"], dtype=float)
    load_w = np.asarray(day["load_10w"], dtype=float) * 10.0
    if roof_w.shape != (48,) or load_w.shape != (48, 55):
        raise ValueError("unexpected day shape")
    available = np.repeat(roof_w[:, None], 55, axis=1)
    available_per_roof_wh = float(np.sum(roof_w) * 0.5)
    total_available_wh = available_per_roof_wh * 55.0

    specifications = [
        ("local", 245.0),
        ("equal", 245.0),
        ("local", 250.0),
        ("equal", 250.0),
        ("none", 235.0),
    ]
    cases: list[dict[str, Any]] = []
    for rule, v0 in specifications:
        no_trim_voltage = np.abs(solve_year_flow(available - load_w, v0))
        no_trim_max = np.max(no_trim_voltage, axis=1)
        if rule == "local":
            power = trim_local(available, load_w, v0)
        elif rule == "equal":
            power = trim_equal(available, load_w, v0)
        else:
            power = available.copy()
        voltage = np.abs(solve_year_flow(power - load_w, v0))
        max_voltage = np.max(voltage, axis=1)
        lowest_voltage = float(np.min(voltage))
        lost = available - power
        lost_wh = float(np.sum(lost) * 0.5)
        lost_pct = 100.0 * lost_wh / total_available_wh
        home_loss_pct = (
            100.0 * np.sum(lost, axis=0) * 0.5 / available_per_roof_wh
            if available_per_roof_wh > 0
            else np.zeros(55)
        )
        if rule == "none":
            trimmed_half_hours = int(np.sum(max_voltage > LIMIT_V))
        else:
            trimmed_half_hours = int(np.sum(np.any(lost > TRIM_THRESHOLD_W, axis=1)))
        cases.append(
            {
                "rule": rule,
                "busbar_voltage_v": v0,
                "power_w": [
                    [round(float(value), 2) for value in row] for row in power
                ],
                "max_voltage_v": _round_list(max_voltage, 6),
                "no_trim_max_voltage_v": _round_list(no_trim_max, 6),
                "lowest_voltage_v": round(lowest_voltage, 6),
                "available_kwh": round(total_available_wh / 1000.0, 6),
                "lost_kwh": round(lost_wh / 1000.0, 6),
                "lost_pct": round(lost_pct, 6),
                "home_loss_pct": _round_list(home_loss_pct, 6),
                "trimmed_half_hours": trimmed_half_hours,
            }
        )

    return {
        "street": STREET,
        "day_id": "hardest",
        "date": day["date"],
        "limit_v": LIMIT_V,
        "homes": 55,
        "half_hours": 48,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--day",
        type=Path,
        default=REPO_ROOT / "web" / "day.json",
        help="day payload JSON path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "tests_web" / "day_fixture.json",
        help="output fixture path",
    )
    args = parser.parse_args()
    fixture = build_fixture(args.day.expanduser())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out} ({len(fixture['cases'])} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
