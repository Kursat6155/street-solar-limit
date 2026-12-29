import json
from pathlib import Path

import numpy as np

import streetsolar as ss

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE_V = 1e-5


def test_stored_opendss_voltages_match_python_flow():
    path = ROOT / "results" / "opendss.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    assert set(cases) == {
        "no_pv",
        "all_pv",
        "worst_seven",
        "best_51",
        "three_phase_all",
    }
    assert payload["meta"]["max_abs_diff_v"] < TOLERANCE_V

    net = ss.default_network()
    phases = [home.phase for home in net.feeder.homes]
    for name, case in cases.items():
        flags = ss.flags_for_homes(case["solar_homes"], net.n_homes)
        if case.get("three_phase"):
            voltage = np.abs(
                ss.exact_voltages(net, flags, ss.Case(three_phase=True))
            )
            opendss_all = np.array(case["opendss_v_all_phases"], dtype=float)
            assert np.max(np.abs(opendss_all - voltage)) < TOLERANCE_V
            own_indices = [
                3 * index + "ABC".index(phases[index]) for index in range(55)
            ]
            opendss_own = np.array(case["opendss_v_own_phase"], dtype=float)
            assert np.max(np.abs(opendss_own - voltage[own_indices])) < TOLERANCE_V
            assert case["max_abs_diff_all_phases_v"] < TOLERANCE_V
            assert case["opendss_max_voltage_v"] == np.float64(
                round(float(np.max(opendss_all)), 6)
            )
        else:
            voltage = np.abs(ss.exact_voltages(net, flags, ss.Case()))
            opendss = np.array(case["opendss_v"], dtype=float)
            assert np.max(np.abs(opendss - voltage)) < TOLERANCE_V
            assert case["max_abs_diff_v"] < TOLERANCE_V
            assert len(opendss) == 55
            assert case["opendss_max_voltage_v"] == np.float64(
                round(float(np.max(opendss)), 6)
            )
