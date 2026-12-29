"""Write reference voltages for comparing the JavaScript and Python flows.

The cases cover no roofs, all roofs, the worst seven, the best 51, all roofs
with three-phase inverters, and a non-default case at 245 V with 5 kW roofs
on the first 20 homes.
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

import streetsolar as ss  # noqa: E402


def _expected(network: Any, homes: list[int], case: ss.Case) -> list[float]:
    flags = ss.flags_for_homes(homes, network.n_homes)
    voltage = ss.exact_voltages(network, flags, case)
    if case.three_phase:
        magnitudes = np.abs(voltage).reshape(network.n_homes, 3).max(axis=1)
    else:
        magnitudes = np.abs(voltage)
    return [round(float(value), 6) for value in magnitudes]


def build_fixture(study_path: Path) -> dict[str, Any]:
    network = ss.default_network()
    study = json.loads(study_path.read_text(encoding="utf-8"))
    base = study["base_case"]
    worst_seven = [int(value) for value in base["worst_seven"]["homes"]]
    best_51 = [int(value) for value in base["enumeration_51"]["lowest_max_homes"]]

    specifications = [
        ("none", [], ss.Case()),
        ("all", list(range(1, 56)), ss.Case()),
        ("worst_seven", worst_seven, ss.Case()),
        ("best_51", best_51, ss.Case()),
        ("three_phase_all", list(range(1, 56)), ss.Case(three_phase=True)),
        (
            "245v_5kw_20_roofs",
            list(range(1, 21)),
            ss.Case(v0=245.0, pv_w=5000.0, load_w=300.0),
        ),
    ]

    cases: list[dict[str, Any]] = []
    for name, homes, case in specifications:
        cases.append(
            {
                "name": name,
                "homes": homes,
                "busbar_voltage_v": float(case.v0),
                "roof_power_w": float(case.pv_w),
                "load_w": float(case.load_w),
                "three_phase": bool(case.three_phase),
                "expected_per_home_v": _expected(network, homes, case),
            }
        )
    return {
        "limit_v": float(ss.Case().limit_v),
        "homes": network.n_homes,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--study",
        type=Path,
        default=REPO_ROOT / "results" / "study.json",
        help="study results JSON path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "tests_web" / "fixture.json",
        help="output fixture path",
    )
    args = parser.parse_args()
    fixture = build_fixture(args.study.expanduser())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out} ({len(fixture['cases'])} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
