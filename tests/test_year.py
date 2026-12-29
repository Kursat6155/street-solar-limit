from pathlib import Path

import numpy as np
import pytest

from streetsolar.year import (
    clear_sky_power,
    solar_power,
    solve_year_flow,
    street_loads,
    trim_equal,
    trim_local,
    year_summary,
)

ROOT = Path(__file__).resolve().parents[1]
PICKS = {
    0: [23, 5347, 6890, 8899, 9677, 11353],
    1: [24, 5544, 7320, 9048, 9866, 11399],
}
REFERENCE = {
    0: {"trimmed_sum_w": 21229.42, "equal_sum_w": 87338.50},
    1: {"trimmed_sum_w": 35848.66, "equal_sum_w": 121103.00},
}


def test_solar_yield_and_clear_sky_bound():
    pv = solar_power()
    assert pv.shape == (17520,)
    assert pv.sum() / 2.0 == pytest.approx(4050.0, abs=1.0)
    assert pv.max() == pytest.approx(3.255, abs=0.01)
    clear = clear_sky_power()
    assert clear.shape == (17520,)
    assert clear.sum() / 2.0 > pv.sum() / 2.0
    assert clear.max() == pytest.approx(3.53, abs=0.02)


def test_two_reference_streets_on_sampled_half_hours():
    pv = solar_power() * 1000.0
    for k, indices in PICKS.items():
        load = street_loads(k)
        pick = np.asarray(indices, dtype=int)
        a = np.repeat(pv[pick, None], 55, axis=1)
        b = load[pick]
        p = trim_local(a, b, 245.0)
        q = trim_equal(a, b, 245.0)
        assert float((a - p).sum()) == pytest.approx(
            REFERENCE[k]["trimmed_sum_w"], rel=2e-4
        )
        assert float((a - q).sum()) == pytest.approx(
            REFERENCE[k]["equal_sum_w"], rel=2e-4
        )
        assert float(np.abs(solve_year_flow(p - b, 245.0)).max()) <= 253.0 + 2e-4
        assert float(np.abs(solve_year_flow(q - b, 245.0)).max()) <= 253.0 + 1e-9


def test_local_trim_complementarity_and_bounds():
    pv = solar_power() * 1000.0
    load = street_loads(0)
    pick = np.asarray(PICKS[0], dtype=int)
    a = np.repeat(pv[pick, None], 55, axis=1)
    b = load[pick]
    p = trim_local(a, b, 245.0)
    assert np.all(p >= -1e-9)
    assert np.all(p <= a + 1e-9)
    voltage = np.abs(solve_year_flow(p - b, 245.0))
    assert float(voltage.max()) <= 253.0 + 1e-4
    trimmed = (a - p) > 0.05
    assert np.any(trimmed)
    assert float(np.max(np.abs(voltage[trimmed] - 253.0))) < 2e-4
    below = voltage < 253.0 - 2e-4
    assert float(np.max(a[below] - p[below])) < 0.05


def test_local_trim_start_full_and_zero_agree():
    pv = solar_power() * 1000.0
    load = street_loads(1)
    pick = np.asarray(PICKS[1], dtype=int)
    a = np.repeat(pv[pick, None], 55, axis=1)
    b = load[pick]
    from_full = trim_local(a, b, 245.0, start="full")
    from_zero = trim_local(a, b, 245.0, start="zero")
    assert float(np.max(np.abs(from_full - from_zero))) < 1.0


def test_equal_cut_never_exceeds_limit():
    pv = solar_power() * 1000.0
    load = street_loads(0)
    pick = np.asarray(PICKS[0], dtype=int)
    a = np.repeat(pv[pick, None], 55, axis=1)
    b = load[pick]
    q = trim_equal(a, b, 247.5)
    assert np.all(q >= 0.0)
    assert np.all(q <= a + 1e-9)
    voltage = np.abs(solve_year_flow(q - b, 247.5))
    assert float(voltage.max()) <= 253.0 + 1e-9


def test_zero_hours_case_at_235_volts():
    summary = year_summary(0, 235.0)
    assert summary["hours"] == 0.0
    assert summary["local"] == 0.0
    assert summary["equal"] == 0.0
    assert summary["worst"] == 0.0
    assert summary["touched"] == 0
    assert summary["over5"] == 0
    assert summary["maxv"] == pytest.approx(250.0495, abs=1e-3)
    assert summary["vmin"] == pytest.approx(225.8426, abs=1e-3)


def test_packaged_data_equal_data_folder():
    for name in ("homes.npz", "weather.npz"):
        repository = (ROOT / "data" / name).read_bytes()
        packaged = (ROOT / "src" / "streetsolar" / "data" / name).read_bytes()
        assert repository == packaged
