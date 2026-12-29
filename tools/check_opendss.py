"""Compare the pure-Python power flow with OpenDSS through opendssdirect.

Run this optional tool with the Python environment that has NumPy and the
package installed (or with ``PYTHONPATH=src``).  The OpenDSS solve itself runs
in a separate interpreter because opendssdirect is not a project dependency.
Set ``OPENDSS_PYTHON`` to a Python executable that can import opendssdirect::

    PYTHONPATH=src python tools/check_opendss.py

The script writes ``results/opendss.json``.  Standard library only is used in
the worker mode, so the separate interpreter needs only opendssdirect.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

V0 = 240.18
PV_W = 3680.0
LOAD_W = 300.0
LIMIT_V = 253.0
PHASE_NODE = {"A": 1, "B": 2, "C": 3}
PHASE_ORDER = ("A", "B", "C")


def _build_cases() -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Return case load specifications (0-based) and solar home lists (1-based)."""
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    import streetsolar

    feeder = streetsolar.load_feeder()
    homes = [(home.bus, home.phase) for home in feeder.homes]
    net = streetsolar.default_network()

    worst_seven = [38, 40, 41, 44, 45, 50, 53]
    best_stats = streetsolar.enumerate_choices(net, n_roofs=51)
    best_51 = list(best_stats.lowest_max_homes)

    cases: list[dict[str, Any]] = []
    solar_lists: list[list[int]] = []

    def own_phase_loads(solar_1based: list[int]) -> list[list[float]]:
        solar_zero = {number - 1 for number in solar_1based}
        loads: list[list[float]] = []
        for index, (bus, phase) in enumerate(homes):
            kw = -(PV_W - LOAD_W) / 1000.0 if index in solar_zero else LOAD_W / 1000.0
            loads.append([index, PHASE_NODE[phase], kw, bus])
        return loads

    cases.append({"name": "no_pv", "loads": own_phase_loads([]), "solar_homes": []})
    solar_lists.append([])
    all_homes = list(range(1, 56))
    cases.append(
        {
            "name": "all_pv",
            "loads": own_phase_loads(all_homes),
            "solar_homes": all_homes,
        }
    )
    solar_lists.append(list(range(1, 56)))
    cases.append(
        {"name": "worst_seven", "loads": own_phase_loads(worst_seven), "solar_homes": worst_seven}
    )
    solar_lists.append(worst_seven)
    cases.append({"name": "best_51", "loads": own_phase_loads(best_51), "solar_homes": best_51})
    solar_lists.append(best_51)

    three_phase_loads: list[list[float]] = []
    per_phase_pv_kw = PV_W / 3.0 / 1000.0
    own_load_kw = LOAD_W / 1000.0
    for index, (bus, phase) in enumerate(homes):
        for node in (1, 2, 3):
            own = PHASE_NODE[phase] == node
            kw = (own_load_kw - per_phase_pv_kw) if own else (-per_phase_pv_kw)
            three_phase_loads.append([index, node, kw, bus])
    cases.append(
        {
            "name": "three_phase_all",
            "loads": three_phase_loads,
            "solar_homes": list(range(1, 56)),
            "three_phase": True,
        }
    )
    solar_lists.append(list(range(1, 56)))
    return cases, solar_lists


def _python_voltage(case_name: str, solar_homes: list[int]):
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    import numpy as np

    import streetsolar

    net = streetsolar.default_network()
    flags = streetsolar.flags_for_homes(solar_homes, net.n_homes)
    if case_name == "three_phase_all":
        voltage = streetsolar.exact_voltages(
            net,
            flags,
            streetsolar.Case(
                v0=V0, pv_w=PV_W, load_w=LOAD_W, limit_v=LIMIT_V, three_phase=True
            ),
        )
        return np.abs(voltage)
    voltage = streetsolar.exact_voltages(
        net,
        flags,
        streetsolar.Case(v0=V0, pv_w=PV_W, load_w=LOAD_W, limit_v=LIMIT_V),
    )
    return np.abs(voltage)


def _run_worker(input_path: Path, output_path: Path) -> None:
    """OpenDSS side: standard library plus opendssdirect only."""
    import opendssdirect as dss  # type: ignore[import-not-found]

    data = json.loads(input_path.read_text(encoding="utf-8"))
    lines = data["lines"]
    busbar = int(data["busbar"])
    v0 = float(data["v0"])
    basekv = math.sqrt(3.0) * v0 / 1000.0
    load_kv = v0 / 1000.0

    outputs: dict[str, dict[str, Any]] = {}
    for case in data["cases"]:
        dss.Basic.ClearAll()
        commands = [
            (
                f"New Circuit.streetsolar bus1={busbar} basekv={basekv:.12f} "
                "pu=1.0 angle=0 phases=3 "
                "R1=1e-9 X1=1e-9 R0=1e-9 X0=1e-9"
            ),
            "Set tolerance=1e-9 maxiterations=1000",
        ]
        for index, (f, t, length, r1, x1, r0, x0) in enumerate(lines):
            commands.append(
                f"New Line.L{index} phases=3 bus1={f} bus2={t} length={length} "
                f"units=km r1={r1} x1={x1} r0={r0} x0={x0}"
            )
        for index, load in enumerate(case["loads"]):
            home_index, node, kw, bus = load
            commands.append(
                f"New Load.H{index} phases=1 bus1={int(bus)}.{int(node)} "
                f"kV={load_kv:.12f} kW={float(kw):.12f} pf=1.0 model=1 "
                "vminpu=0.5 vmaxpu=1.5"
            )
        commands.append("Solve")
        dss.Text.Commands("\n".join(commands))
        if not dss.Solution.Converged():
            raise RuntimeError(f"OpenDSS did not converge for case {case['name']}")
        names = dss.Circuit.AllNodeNames()
        raw = dss.Circuit.AllBusVolts()
        magnitude: dict[str, float] = {}
        for name, re, im in zip(names, raw[0::2], raw[1::2]):
            magnitude[str(name)] = math.hypot(float(re), float(im))
        volts = [magnitude[node] for node in case["nodes"]]
        outputs[case["name"]] = {
            "voltages_v": volts,
            "converged": bool(dss.Solution.Converged()),
            "iterations": int(dss.Solution.Iterations()),
        }
    output_path.write_text(json.dumps(outputs, sort_keys=True), encoding="utf-8")


def _make_worker_cases(
    cases: list[dict[str, Any]], homes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    worker_cases: list[dict[str, Any]] = []
    for case in cases:
        if case.get("three_phase"):
            nodes = [
                f"{homes[home_index]['bus']}.{phase_node}"
                for home_index in range(len(homes))
                for phase_node in (1, 2, 3)
            ]
        else:
            nodes = [
                f"{homes[index]['bus']}.{PHASE_NODE[homes[index]['phase']]}"
                for index in range(len(homes))
            ]
        worker_cases.append(
            {
                "name": case["name"],
                "loads": case["loads"],
                "nodes": nodes,
            }
        )
    return worker_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opendss-python",
        default=os.environ.get("OPENDSS_PYTHON", ""),
        help="Python executable that can import opendssdirect (default: $OPENDSS_PYTHON)",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "results" / "opendss.json"),
        help="Output JSON path",
    )
    parser.add_argument("--worker", nargs=2, metavar=("INPUT", "OUTPUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        _run_worker(Path(args.worker[0]), Path(args.worker[1]))
        return

    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    import numpy as np

    import streetsolar

    opendss_python = args.opendss_python
    if not opendss_python:
        raise SystemExit(
            "Set OPENDSS_PYTHON to a Python interpreter with opendssdirect installed."
        )
    if not Path(opendss_python).is_file() and not (
        os.sep not in opendss_python
    ):
        raise SystemExit(f"OPENDSS_PYTHON not found: {opendss_python}")

    feeder = streetsolar.load_feeder()
    homes_data = [
        {"bus": home.bus, "phase": home.phase} for home in feeder.homes
    ]
    cases, solar_lists = _build_cases()
    worker_cases = _make_worker_cases(cases, homes_data)
    worker_input = {
        "busbar": feeder.busbar,
        "v0": V0,
        "lines": [
            [
                line.from_bus,
                line.to_bus,
                line.length_km,
                line.r1_ohm_per_km,
                line.x1_ohm_per_km,
                line.r0_ohm_per_km,
                line.x0_ohm_per_km,
            ]
            for line in feeder.lines
        ],
        "cases": worker_cases,
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = Path(temp_dir) / "input.json"
        output_path = Path(temp_dir) / "output.json"
        input_path.write_text(json.dumps(worker_input), encoding="utf-8")
        command = [
            opendss_python,
            str(Path(__file__).resolve()),
            "--worker",
            str(input_path),
            str(output_path),
        ]
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            raise SystemExit(
                "OpenDSS worker failed:\n" + completed.stdout + "\n" + completed.stderr
            )
        opendss_output = json.loads(output_path.read_text(encoding="utf-8"))

    results: dict[str, Any] = {"meta": {}, "cases": {}}
    overall_max_diff = 0.0
    for case, solar_homes in zip(cases, solar_lists):
        name = case["name"]
        python_mag = _python_voltage(name, solar_homes)
        opendss_mag = np.asarray(opendss_output[name]["voltages_v"], dtype=float)
        if case.get("three_phase"):
            own_indices = [
                3 * index + "ABC".index(homes_data[index]["phase"])
                for index in range(len(homes_data))
            ]
            python_all = python_mag
            own_python = python_all[own_indices]
            own_opendss = opendss_mag[own_indices]
            diff_own = own_opendss - own_python
            diff_all = opendss_mag - python_all
            max_diff_own = float(np.max(np.abs(diff_own)))
            max_diff_all = float(np.max(np.abs(diff_all)))
            overall_max_diff = max(overall_max_diff, max_diff_all)
            digit = 9
            results["cases"][name] = {
                "solar_homes": list(solar_homes),
                "three_phase": True,
                "all_phases_order": "home-major: home1 A,B,C, home2 A,B,C, ...",
                "opendss_v_own_phase": [round(float(v), digit) for v in own_opendss],
                "python_v_own_phase": [round(float(v), digit) for v in own_python],
                "max_abs_diff_own_phase_v": round(max_diff_own, 12),
                "opendss_v_all_phases": [round(float(v), digit) for v in opendss_mag],
                "python_v_all_phases": [round(float(v), digit) for v in python_all],
                "abs_diff_all_phases_v": [round(float(v), 12) for v in diff_all],
                "max_abs_diff_all_phases_v": round(max_diff_all, 12),
                "opendss_max_voltage_v": round(float(np.max(opendss_mag)), 6),
                "python_max_voltage_v": round(float(np.max(python_all)), 6),
                "opendss_converged": opendss_output[name]["converged"],
                "opendss_iterations": opendss_output[name]["iterations"],
            }
        else:
            diff = opendss_mag - python_mag
            max_diff = float(np.max(np.abs(diff)))
            overall_max_diff = max(overall_max_diff, max_diff)
            results["cases"][name] = {
                "solar_homes": list(solar_homes),
                "three_phase": False,
                "opendss_v": [round(float(v), 9) for v in opendss_mag],
                "python_v": [round(float(v), 9) for v in python_mag],
                "abs_diff_v": [round(float(v), 12) for v in diff],
                "max_abs_diff_v": round(max_diff, 12),
                "opendss_max_voltage_v": round(float(np.max(opendss_mag)), 6),
                "python_max_voltage_v": round(float(np.max(python_mag)), 6),
                "opendss_converged": opendss_output[name]["converged"],
                "opendss_iterations": opendss_output[name]["iterations"],
            }

    results["meta"] = {
        "v0_v": V0,
        "pv_w": PV_W,
        "load_w": LOAD_W,
        "limit_v": LIMIT_V,
        "source_stiff_impedance_ohm": 1e-9,
        "opendss_tolerance": 1e-9,
        "vminpu": 0.5,
        "vmaxpu": 1.5,
        "max_abs_diff_v": round(overall_max_diff, 12),
        "note": (
            "Three-phase all case stores home own-phase voltages and all 165 "
            "home-bus phase voltages in home-major order."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    print(f"Maximum absolute difference: {overall_max_diff:.3e} V")
    for name, payload in sorted(results["cases"].items()):
        key = (
            "max_abs_diff_all_phases_v"
            if payload.get("three_phase")
            else "max_abs_diff_v"
        )
        print(f"  {name}: {payload[key]:.3e} V")


if __name__ == "__main__":
    main()
