import json
from pathlib import Path

import numpy as np
import pytest

import streetsolar as ss
from streetsolar.feeder import (
    Line,
    build_network,
    feeder_from_dict,
    line_phase_matrix,
    phase_units,
    solve_fixed_point,
    solve_fixed_point_batch,
)

ROOT = Path(__file__).resolve().parents[1]


def test_packaged_feeder_loads_and_has_expected_shape():
    feeder = ss.load_feeder()
    assert len(feeder.homes) == 55
    assert len(feeder.lines) == 905
    assert feeder.busbar == 1
    network = build_network(feeder)
    assert network.transfer.shape == (55, 55)
    assert network.transfer_three_phase.shape == (165, 165)
    assert line_phase_matrix(feeder.lines[0]).shape == (3, 3)
    assert np.allclose(phase_units(), np.exp(1j * np.deg2rad([0, -120, 120])))


def test_phase_matrix_uses_sequence_values():
    line = Line(
        from_bus=1,
        to_bus=2,
        length_km=0.1,
        r1_ohm_per_km=0.446,
        x1_ohm_per_km=0.071,
        r0_ohm_per_km=1.505,
        x0_ohm_per_km=0.083,
    )
    matrix = line_phase_matrix(line)
    z0 = complex(1.505, 0.083) * 0.1
    z1 = complex(0.446, 0.071) * 0.1
    expected_self = (z0 + 2.0 * z1) / 3.0
    expected_mutual = (z0 - z1) / 3.0
    assert matrix[0, 0] == pytest.approx(expected_self)
    assert matrix[1, 1] == pytest.approx(expected_self)
    assert matrix[0, 1] == pytest.approx(expected_mutual)
    assert matrix[1, 0] == pytest.approx(expected_mutual)
    assert matrix[0, 2] == pytest.approx(expected_mutual)


def _two_home_feeder(phases):
    data = {
        "source": "two-home test",
        "busbar": 1,
        "line_columns": [
            "from_bus",
            "to_bus",
            "length_km",
            "r1_ohm_per_km",
            "x1_ohm_per_km",
            "r0_ohm_per_km",
            "x0_ohm_per_km",
        ],
        "lines": [
            [1, 2, 1.0, 0.014, 0.003, 0.032, 0.006],
            [2, 3, 1.0, 0.014, 0.003, 0.032, 0.006],
        ],
        "homes": [[2, phases[0]], [3, phases[1]]],
        "bus_xy_m": {"1": [0.0, 0.0], "2": [1.0, 0.0], "3": [2.0, 0.0]},
    }
    return feeder_from_dict(data)


@pytest.mark.parametrize(
    "phases, expected_m12",
    [
        ("AA", 0.02 + 0.004j),
        ("AB", 0.006 + 0.001j),
    ],
)
def test_two_home_transfer_matrix_hand_values(phases, expected_m12):
    feeder = _two_home_feeder(phases)
    network = build_network(feeder)
    assert network.transfer[0, 0] == pytest.approx(0.02 + 0.004j)
    assert network.transfer[0, 1] == pytest.approx(expected_m12)
    assert network.transfer[1, 0] == pytest.approx(expected_m12)
    assert network.transfer[1, 1] == pytest.approx(0.04 + 0.008j)


def test_two_home_fixed_point_one_phase_and_two_phases():
    z_s = 0.02 + 0.004j

    # One phase, both homes on A, 1000 W at home 1 only.
    feeder_one = _two_home_feeder("AA")
    network_one = build_network(feeder_one)
    voltage_one = solve_fixed_point(
        network_one.transfer,
        np.array([240.0, 240.0], dtype=complex),
        np.array([1000.0, 0.0], dtype=complex),
    )
    assert np.abs(voltage_one) == pytest.approx(
        np.array([240.08330384, 240.08330384]), abs=2e-4
    )
    # First-order hand check: both rise by Re(z_s) * 1000 / 240.
    assert np.max(np.abs(voltage_one)) - 240.0 == pytest.approx(
        0.02 * 1000.0 / 240.0, abs=1e-4
    )

    # Two phases, home 1 on A and home 2 on B.
    feeder_two = _two_home_feeder("AB")
    network_two = build_network(feeder_two)
    source_two = 240.0 * np.array([1.0, np.exp(-2j * np.pi / 3)])
    voltage_two = solve_fixed_point(
        network_two.transfer,
        source_two,
        np.array([1000.0, 0.0], dtype=complex),
    )
    assert np.abs(voltage_two) == pytest.approx(
        np.array([240.08330384, 239.98389659]), abs=2e-4
    )
    assert np.max(np.abs(voltage_two)) - 240.0 == pytest.approx(
        0.02 * 1000.0 / 240.0, abs=1e-4
    )
    assert np.abs(voltage_two[1]) - 240.0 == pytest.approx(
        -0.01610341, abs=1e-4
    )
    assert z_s.imag == pytest.approx(0.004)


def test_two_home_linear_coefficients_have_expected_sign():
    net_two = build_network(_two_home_feeder("AB"))
    model = ss.linear_model(net_two, ss.Case(v0=240.0, pv_w=1000.0, load_w=0.0))
    # c[i, j]: node i voltage change from roof j.
    z_m = 0.006 + 0.001j
    assert model.coeff_v[0, 0] == pytest.approx(0.02 * 1000.0 / 240.0, abs=1e-9)
    assert model.coeff_v[1, 0] == pytest.approx(
        (z_m * np.exp(2j * np.pi / 3)).real * 1000.0 / 240.0, abs=1e-9
    )
    assert model.coeff_v[1, 0] == pytest.approx(-0.01610844, abs=1e-6)
    assert model.coeff_v[1, 0] < 0.0
    assert model.coeff_v[0, 1] == pytest.approx(
        (z_m * np.exp(-2j * np.pi / 3)).real * 1000.0 / 240.0, abs=1e-9
    )
    assert model.coeff_v[0, 1] < 0.0


def test_batch_solver_matches_single_solver():
    net = build_network(_two_home_feeder("AB"))
    source = 240.0 * np.array([1.0, np.exp(-2j * np.pi / 3)])
    injections = np.array([[1000.0, 0.0], [500.0, -300.0]], dtype=complex)
    batch = solve_fixed_point_batch(net.transfer, source, injections)
    for row in range(2):
        single = solve_fixed_point(net.transfer, source, injections[row])
        assert np.allclose(batch[row], single, atol=1e-9)


def test_clear_data_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        ss.load_feeder(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        ss.load_feeder(bad_json)

    with pytest.raises(ValueError):
        feeder_from_dict({"source": "x"})

    bad_phase = json.loads((ROOT / "data" / "feeder.json").read_text(encoding="utf-8"))
    bad_phase["homes"][0][1] = "D"
    with pytest.raises(ValueError):
        feeder_from_dict(bad_phase)

    disconnected = {
        "source": "x",
        "busbar": 1,
        "lines": [[1, 2, 1.0, 0.1, 0.1, 0.3, 0.1]],
        "homes": [[3, "A"]],
        "bus_xy_m": {"1": [0, 0], "2": [1, 0], "3": [2, 0]},
    }
    with pytest.raises(ValueError):
        feeder_from_dict(disconnected)

    negative_length = {
        "source": "x",
        "busbar": 1,
        "lines": [[1, 2, -1.0, 0.1, 0.1, 0.3, 0.1]],
        "homes": [[2, "A"]],
        "bus_xy_m": {"1": [0, 0], "2": [1, 0]},
    }
    with pytest.raises(ValueError):
        feeder_from_dict(negative_length)


def test_clear_solver_and_flag_errors():
    with pytest.raises(ValueError):
        solve_fixed_point(np.zeros((2, 3)), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError):
        solve_fixed_point(np.zeros((2, 2)), np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError):
        ss.exact_max_voltage(None, np.zeros(54))
    with pytest.raises(ValueError):
        ss.exact_max_voltage(None, np.full(55, 0.5))
    with pytest.raises(ValueError):
        ss.flags_for_homes([1, 1], 55)
    with pytest.raises(ValueError):
        ss.flags_for_homes([0], 55)
    with pytest.raises(ValueError):
        ss.Case(v0=0.0)
    with pytest.raises(ValueError):
        ss.Case(pv_pf=0.0)
    with pytest.raises(ValueError):
        ss.enumerate_choices(n_roofs=56)
    with pytest.raises(ValueError):
        ss.prove_maximum(lower_bound=56)
