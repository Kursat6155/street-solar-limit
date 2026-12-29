import time

import numpy as np
import pytest

import streetsolar as ss


def test_base_case_known_maxima_and_linear_sign_fraction():
    net = ss.default_network()
    assert ss.exact_max_voltage(net, np.zeros(55)) == pytest.approx(
        239.859, abs=5e-4
    )
    assert ss.exact_max_voltage(net, np.ones(55)) == pytest.approx(
        256.334, abs=5e-4
    )
    model = ss.linear_model(net)
    assert model.voltage_reference == pytest.approx(238.650, abs=5e-4)
    negative_fraction = float(np.mean(model.coeff_v < 0.0))
    assert negative_fraction == pytest.approx(0.66, abs=0.01)


def test_base_case_known_safe_anywhere_and_worst_sets():
    net = ss.default_network()
    result = ss.safe_anywhere(net, detailed=True)
    assert result.n == 6
    assert result.first_failing_n == 7
    assert result.worst_safe_v == pytest.approx(252.438, abs=5e-4)
    assert result.worst_safe_homes == (38, 40, 41, 45, 50, 53)
    assert result.worst_failing_v == pytest.approx(253.884, abs=5e-4)
    assert result.worst_failing_homes == (38, 40, 41, 44, 45, 50, 53)

    worst_seven = ss.flags_for_homes([38, 40, 41, 44, 45, 50, 53])
    assert ss.exact_max_voltage(net, worst_seven) == pytest.approx(
        253.884, abs=5e-4
    )


def test_base_case_best_choice_reaches_51():
    net = ss.default_network()
    result = ss.best_choice(net, detailed=True)
    assert result.n == 51
    assert len(result.homes) == 51
    assert result.max_voltage_v <= 253.0 + 1e-9
    assert result.milp_n >= 1
    flags = ss.flags_for_homes(result.homes)
    assert ss.exact_max_voltage(net, flags) == pytest.approx(
        result.max_voltage_v, abs=1e-9
    )


def test_prove_maximum_checks_52_to_55_quickly():
    net = ss.default_network()
    started = time.perf_counter()
    proof = ss.prove_maximum(net, lower_bound=51)
    elapsed = time.perf_counter() - started
    assert proof.maximum == 51
    assert proof.proven is True
    assert sorted(proof.checked) == [52, 53, 54, 55]
    expected_choices = {52: 26235, 53: 1485, 54: 55, 55: 1}
    expected_lowest = {52: 253.261, 53: 254.630, 54: 254.868, 55: 256.334}
    for count, stats in proof.checked.items():
        assert stats.choices == expected_choices[count]
        assert stats.fit_count == 0
        assert stats.lowest_max_v == pytest.approx(expected_lowest[count], abs=1e-3)
    assert elapsed < 15.0


def test_safe_anywhere_is_monotone_in_voltage():
    net = ss.default_network()
    voltages = [235.0, 237.5, 240.18, 242.5, 245.0, 247.5, 250.0]
    safe_counts = [
        ss.safe_anywhere(net, ss.Case(v0=value)) for value in voltages
    ]
    assert all(
        safe_counts[index] >= safe_counts[index + 1]
        for index in range(len(safe_counts) - 1)
    )
    assert safe_counts[2] == 6
    assert safe_counts[0] > 6
    assert safe_counts[-1] < 6

    maxima = [
        ss.exact_max_voltage(net, np.ones(55), ss.Case(v0=value))
        for value in (235.0, 245.0, 250.0)
    ]
    assert maxima[0] < maxima[1] < maxima[2]


def test_three_phase_measure_known_check_values():
    net = ss.default_network()
    case = ss.Case(three_phase=True)
    assert ss.exact_max_voltage(net, np.ones(55), case) == pytest.approx(
        253.101, abs=5e-4
    )
    assert ss.safe_anywhere(net, case) == 52
    assert ss.best_choice(net, case) >= 54


def test_rephased_network_alternates_phases_by_path_length():
    net = ss.default_network()
    rephased = ss.rephase_by_distance(net)
    counts = np.bincount(rephased.phase_indices, minlength=3)
    assert counts.tolist() == [19, 18, 18]
    order = np.lexsort((np.arange(55), net.path_length_km))
    assert rephased.phase_indices[order].tolist() == [
        index % 3 for index in range(55)
    ]
