"""Export the compact street model used by the static browser page.

The output ``web/street.json`` contains merged cable polylines in metres
(y up), the 55 single-phase homes, the upper-triangle shared-path impedance
sums as micro-ohm integers, and the worst-seven and best-51 presets.  Running
the script twice produces identical bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

import streetsolar as ss  # noqa: E402


def _round_point(point: tuple[float, float]) -> list[float]:
    x = round(float(point[0]), 3)
    y = round(float(point[1]), 3)
    return [0.0 if x == 0.0 else x, 0.0 if y == 0.0 else y]


def _simplify(points: list[tuple[float, float]], tol_m: float = 1e-4) -> list[tuple[float, float]]:
    """Drop interior points that lie on the straight line between neighbours."""
    if len(points) <= 2:
        return points
    kept = [points[0]]
    for index in range(1, len(points) - 1):
        ax, ay = kept[-1]
        bx, by = points[index]
        cx, cy = points[index + 1]
        dx = cx - ax
        dy = cy - ay
        length = math.hypot(dx, dy)
        if length < 1e-12:
            continue
        cross = abs((bx - ax) * dy - (by - ay) * dx) / length
        if cross > tol_m:
            kept.append(points[index])
    if points[-1] != kept[-1]:
        kept.append(points[-1])
    return kept


def _cable_polylines(feeder: Any) -> list[list[list[float]]]:
    """Merge the radial line segments into polylines between branch points."""
    coordinates = {
        int(key): (float(value[0]), float(value[1]))
        for key, value in feeder.bus_xy_m.items()
    }
    adjacency: dict[int, list[int]] = defaultdict(list)
    for line in feeder.lines:
        adjacency[line.from_bus].append(line.to_bus)
        adjacency[line.to_bus].append(line.from_bus)
    for bus in adjacency:
        adjacency[bus].sort()

    important = {
        bus for bus, neighbours in adjacency.items() if len(neighbours) != 2
    }
    important.add(feeder.busbar)
    visited: set[frozenset[int]] = set()
    polylines: list[list[list[float]]] = []

    for start in sorted(important):
        for first in adjacency[start]:
            edge = frozenset((start, first))
            if edge in visited:
                continue
            visited.add(edge)
            buses = [start, first]
            previous, current = start, first
            while current not in important:
                neighbours = adjacency[current]
                following = neighbours[0] if neighbours[1] == previous else neighbours[1]
                next_edge = frozenset((current, following))
                if next_edge in visited:
                    break
                visited.add(next_edge)
                buses.append(following)
                previous, current = current, following
            points = [coordinates[bus] for bus in buses]
            points = _simplify(points)
            polylines.append([_round_point(point) for point in points])

    if len(visited) != len(feeder.lines):
        raise RuntimeError(
            f"cable merge visited {len(visited)} of {len(feeder.lines)} segments"
        )
    return polylines


def _upper_triangle(matrix: np.ndarray, scale: float = 1e6) -> tuple[list[int], list[int]]:
    """Return real and imaginary upper-triangle entries as integers."""
    n = matrix.shape[0]
    real: list[int] = []
    imag: list[int] = []
    for i in range(n):
        for j in range(i, n):
            z = complex(matrix[i, j])
            real.append(int(round(z.real * scale)))
            imag.append(int(round(z.imag * scale)))
    return real, imag


def _max_voltage(network: Any, homes: list[int], case: ss.Case) -> float:
    flags = ss.flags_for_homes(homes, network.n_homes)
    return float(ss.exact_max_voltage(network, flags, case))


def build_street(study_path: Path) -> dict[str, Any]:
    """Build the complete browser payload from the packaged feeder and study."""
    network = ss.default_network()
    feeder = network.feeder
    case = ss.Case()
    study = json.loads(study_path.read_text(encoding="utf-8"))
    base = study["base_case"]
    worst_homes = [int(value) for value in base["worst_seven"]["homes"]]
    best_homes = [int(value) for value in base["enumeration_51"]["lowest_max_homes"]]
    adoption = base["random_adoption"]

    self_re, self_im = _upper_triangle(network.shared_self)
    mutual_re, mutual_im = _upper_triangle(network.shared_mutual)

    homes = []
    for index, home in enumerate(feeder.homes):
        x, y = network.xy_m[index]
        homes.append(
            {
                "number": int(home.number),
                "phase": str(home.phase),
                "x": round(float(x), 3),
                "y": round(float(y), 3),
            }
        )

    busbar = feeder.bus_xy_m[str(feeder.busbar)]
    return {
        "meta": {
            "description": "One published low-voltage test street, one sunny moment.",
            "coordinates": "metres, y up, original feeder bus coordinates",
            "impedance_order": "upper triangle row by row, i <= j",
            "impedance_unit": "micro-ohm",
            "impedance_scale": 1000000,
            "voltage_limit_v": float(case.limit_v),
            "phase_colors": {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"},
        },
        "source": str(feeder.source),
        "credit": (
            "IEEE PES European Low Voltage Test Feeder via pandapower, "
            "BSD-3-Clause"
        ),
        "transformer": _round_point((float(busbar[0]), float(busbar[1]))),
        "cables": _cable_polylines(feeder),
        "homes": homes,
        "impedances": {
            "n": int(network.n_homes),
            "scale": 1000000,
            "unit": "micro-ohm",
            "order": "upper triangle row by row, i <= j",
            "zself_re": self_re,
            "zself_im": self_im,
            "zmutual_re": mutual_re,
            "zmutual_im": mutual_im,
        },
        "presets": {
            "worst_seven": {
                "label": "Worst 7",
                "homes": worst_homes,
                "max_voltage_v": round(_max_voltage(network, worst_homes, case), 6),
            },
            "best_51": {
                "label": "Best 51",
                "homes": best_homes,
                "max_voltage_v": round(_max_voltage(network, best_homes, case), 6),
            },
        },
        "facts": {
            "defaults": {
                "busbar_voltage_v": float(case.v0),
                "roof_power_w": float(case.pv_w),
                "load_w": float(case.load_w),
                "limit_v": float(case.limit_v),
            },
            "maximum_roofs": int(base["proof"]["maximum"]),
            "safe_anywhere": int(base["safe_anywhere"]),
            "choices_51": int(base["enumeration_51"]["choices"]),
            "fitting_51": int(base["enumeration_51"]["fit_count"]),
            "random_adoption": {
                "p5": float(adoption["p5"]),
                "p50": float(adoption["p50"]),
                "p95": float(adoption["p95"]),
            },
        },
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
        default=REPO_ROOT / "web" / "street.json",
        help="output JSON path",
    )
    args = parser.parse_args()
    payload = build_street(args.study.expanduser())
    text = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(
        f"wrote {args.out} ({len(text.encode('utf-8'))} bytes, "
        f"{len(payload['cables'])} cable polylines)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
