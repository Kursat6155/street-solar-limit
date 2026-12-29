"""Whole-year simulation of rooftop solar on one low-voltage street.

The model reuses the feeder and phase-domain power flow from v0.1.0.  Every
half hour of 2013, 55 London homes draw real demand from ``data/homes.npz``
and every roof produces solar power from the weather in ``data/weather.npz``.
When a home would pass 253 V, its inverter trims power in one of two ways:

* :func:`trim_local`: each inverter lowers only its own power until its own
  voltage sits at the limit.
* :func:`trim_equal`: all roofs run at one common share of available power,
  the largest share that keeps every home at or below the limit.

All energies are counted against the annual solar energy available to the
street.  Inputs are real half-hourly data; the electrical model is the same
stiff-busbar, single-phase-per-home feeder as in v0.1.0.
"""

from __future__ import annotations

import io
from functools import lru_cache
from importlib import resources

import numpy as np

from .feeder import Network, default_network, phase_units

HALF_HOURS_PER_YEAR = 17_520
HOMES_IN_STREET = 55
HOMES_IN_POPULATION = 220
DEFAULT_VOLTAGE_V = 240.18
LIMIT_V = 253.0
LOCAL_TOLERANCE_V = 1e-4
EQUAL_ITERATIONS = 22


def _read_npz(name: str) -> dict[str, np.ndarray]:
    """Read a NumPy archive shipped inside the package."""
    resource = resources.files("streetsolar").joinpath(f"data/{name}")
    with resource.open("rb") as handle:
        payload = np.load(io.BytesIO(handle.read()))
        return {key: payload[key] for key in payload.files}


@lru_cache(maxsize=1)
def load_weather() -> dict[str, np.ndarray]:
    """Return the hourly 2013 London weather arrays in physical units.

    Keys are ``ghi`` (W/m2), ``dhi`` (W/m2), ``dni`` (W/m2), and ``temp``
    (degrees C).  Each array has 8,760 entries.  Radiation at stamp ``h`` is
    the mean over the hour before ``h``.
    """
    raw = _read_npz("weather.npz")
    return {
        "ghi": raw["ghi"].astype(float),
        "dhi": raw["dhi"].astype(float),
        "dni": raw["dni"].astype(float) / 10.0,
        "temp": raw["temp"].astype(float) / 10.0,
    }


@lru_cache(maxsize=1)
def _home_power_w() -> np.ndarray:
    """Return the 220-home demand matrix in W with shape (17520, 220)."""
    raw = _read_npz("homes.npz")["power_10w"]
    if raw.shape != (HOMES_IN_POPULATION, HALF_HOURS_PER_YEAR):
        raise ValueError(f"unexpected homes shape {raw.shape}")
    return raw.T.astype(float) * 10.0


def solar_power(
    *,
    kwp: float = 4.0,
    system_loss: float = 0.14,
    tilt_deg: float = 35.0,
    azimuth_deg: float = 0.0,
    inverter_kw: float = 3.68,
    lat_deg: float = 51.507,
    lon_deg: float = -0.128,
    albedo: float = 0.2,
    temp_coeff_per_c: float = -0.004,
) -> np.ndarray:
    """Return AC solar power in kW at each half hour of 2013 for one roof.

    The roof is 4 kWp facing south at 35 degrees.  Plane-of-array irradiance
    uses an isotropic diffuse sky and ground reflection with albedo 0.2.
    Cell temperature is ``T + 25 POA / 800`` with a -0.4 %/C coefficient, and
    14 % system losses are applied before clipping at the 3.68 kW inverter.
    The array has 17,520 entries; the weather stamp is shifted by one hour
    because each stamp describes the preceding hour.
    """
    weather = load_weather()
    stacked = np.column_stack(
        [weather["ghi"], weather["dhi"], weather["dni"], weather["temp"]]
    )
    shifted = np.vstack([stacked[1:], stacked[-1:]])
    ghi, dhi, dni, temp = np.repeat(shifted, 2, axis=0).T
    hours = (np.arange(HALF_HOURS_PER_YEAR) + 0.5) * 0.5
    day_of_year = np.floor(hours / 24.0) + 1.0
    b = 2.0 * np.pi * (day_of_year - 81.0) / 364.0
    eot = 9.87 * np.sin(2.0 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    decl = np.radians(23.45) * np.sin(
        2.0 * np.pi * (284.0 + day_of_year) / 365.0
    )
    hour_angle = np.radians(
        15.0 * (hours % 24.0 + eot / 60.0 + lon_deg / 15.0 - 12.0)
    )
    lat = np.radians(lat_deg)
    tilt = np.radians(tilt_deg)
    azimuth = np.radians(azimuth_deg)
    cos_zenith = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(
        hour_angle
    )
    cos_incidence = np.cos(tilt) * cos_zenith + np.sin(tilt) * (
        np.cos(azimuth)
        * (
            np.sin(lat) * np.cos(decl) * np.cos(hour_angle)
            - np.cos(lat) * np.sin(decl)
        )
        + np.sin(azimuth) * np.cos(decl) * np.sin(hour_angle)
    )
    poa = (
        np.where(cos_zenith > 0.0, dni * np.clip(cos_incidence, 0.0, None), 0.0)
        + dhi * (1.0 + np.cos(tilt)) / 2.0
        + albedo * ghi * (1.0 - np.cos(tilt)) / 2.0
    )
    cell_temp = temp + poa * 25.0 / 800.0
    dc_kw = (
        kwp
        * poa
        / 1000.0
        * (1.0 + temp_coeff_per_c * (cell_temp - 25.0))
        * (1.0 - system_loss)
    )
    return np.clip(dc_kw, 0.0, inverter_kw)


def clear_sky_power(
    *,
    lat_deg: float = 51.5,
    lon_deg: float = -0.12,
    tilt_deg: float = 35.0,
    kwp: float = 4.0,
    performance_ratio: float = 0.86,
    inverter_kw: float = 3.68,
    albedo: float = 0.2,
    solar_constant: float = 1353.0,
    clearness: float = 0.7,
    diffuse_fraction: float = 0.12,
) -> np.ndarray:
    """Return cloudless-sky AC power in kW for each half hour of 2013.

    This is an upper bound with no clouds all year.  The simple clear-sky
    model uses air mass ``1 / max(cos zenith, 0.02)``, direct normal
    irradiance ``1353 * 0.7 ** (air_mass ** 0.678)``, diffuse irradiance
    ``0.12 * DNI``, and a constant performance ratio of 0.86 before the
    3.68 kW inverter limit.  The sun position is evaluated at the midpoint of
    each half hour.
    """
    hours = (np.arange(HALF_HOURS_PER_YEAR) + 0.5) * 0.5
    days = hours / 24.0
    b = 2.0 * np.pi * (days - 81.0) / 365.0
    eot = 9.87 * np.sin(2.0 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    decl = np.radians(23.45) * np.sin(2.0 * np.pi * (284.0 + days + 1.0) / 365.0)
    hour_angle = np.radians(
        15.0 * ((hours % 24.0) - 12.0 + lon_deg / 15.0 + eot / 60.0)
    )
    lat = np.radians(lat_deg)
    tilt = np.radians(tilt_deg)
    cos_zenith = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(
        hour_angle
    )
    cos_incidence = np.sin(lat - tilt) * np.sin(decl) + np.cos(
        lat - tilt
    ) * np.cos(decl) * np.cos(hour_angle)
    sun_up = cos_zenith > 0.02
    air_mass = 1.0 / np.maximum(cos_zenith, 0.02)
    dni = np.where(
        sun_up, solar_constant * clearness ** (air_mass**0.678), 0.0
    )
    diffuse = diffuse_fraction * dni
    poa = np.where(
        sun_up,
        dni * np.clip(cos_incidence, 0.0, None)
        + diffuse * (1.0 + np.cos(tilt)) / 2.0
        + albedo
        * (dni * np.clip(cos_zenith, 0.0, None) + diffuse)
        * (1.0 - np.cos(tilt))
        / 2.0,
        0.0,
    )
    return np.minimum(kwp * performance_ratio * poa / 1000.0, inverter_kw)


def street_loads(k: int = 0) -> np.ndarray:
    """Return the half-hourly demand in W for 55 homes of street ``k``.

    The homes are drawn without replacement from the 220-home population with
    ``numpy.random.default_rng(k).choice(220, 55, replace=False)``.  The
    result has shape ``(17520, 55)``.
    """
    homes = _home_power_w()
    chosen = np.random.default_rng(int(k)).choice(
        HOMES_IN_POPULATION, HOMES_IN_STREET, replace=False
    )
    return homes[:, chosen]


def solve_year_flow(
    injections: np.ndarray,
    v0: float = DEFAULT_VOLTAGE_V,
    *,
    network: Network | None = None,
    initial: np.ndarray | None = None,
    tol: float = 1e-9,
    max_iter: int = 80,
) -> np.ndarray:
    """Solve the fixed-point flow for a batch of real net exports in W.

    ``injections`` has shape ``(T, 55)`` and is positive for export.  Returns
    complex home voltages with shape ``(T, 55)``.
    """
    net = default_network() if network is None else network
    s = np.asarray(injections, dtype=float)
    n = net.n_homes
    if s.ndim != 2 or s.shape[1] != n:
        raise ValueError(f"injections must have shape (T, {n})")
    if s.shape[0] == 0:
        return np.empty((0, n), dtype=complex)
    source = float(v0) * phase_units()[net.phase_indices]
    matrix = net.transfer
    if initial is None:
        voltage = np.tile(source, (s.shape[0], 1))
    else:
        voltage = np.asarray(initial, dtype=complex).copy()
        if voltage.shape != s.shape:
            raise ValueError("initial voltage has the wrong shape")
    for _ in range(max_iter):
        updated = source[None, :] + (np.conj(s) / np.conj(voltage)) @ matrix.T
        if float(np.max(np.abs(updated - voltage))) <= tol:
            return updated
        voltage = updated
    raise RuntimeError(
        f"year flow did not converge within {max_iter} iterations"
    )


def _local_matrix(v0: float, net: Network) -> np.ndarray:
    """Return the linear voltage-rise sensitivity used by local trimming."""
    units = phase_units()[net.phase_indices]
    j1 = np.real(net.transfer * (units[None, :] / units[:, None]))
    return j1 / (float(v0) * 1.03)


def _check_trim_inputs(available: np.ndarray, load: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(available, dtype=float)
    b = np.asarray(load, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError("available and load must be 2-D arrays of the same shape")
    if np.any(a < 0.0):
        raise ValueError("available power must be non-negative")
    return a, b


def _trim_local(
    available: np.ndarray,
    load: np.ndarray,
    v0: float,
    net: Network,
    limit: float,
    tolerance: float,
    max_outer: int,
    start: str | np.ndarray,
) -> np.ndarray:
    a, b = _check_trim_inputs(available, load)
    if a.shape[0] == 0:
        return a.copy()
    if isinstance(start, str):
        if start == "full":
            p = a.copy()
        elif start == "zero":
            p = np.zeros_like(a)
        else:
            raise ValueError("start must be 'full', 'zero', or an array")
    else:
        p = np.asarray(start, dtype=float).copy()
        if p.shape != a.shape:
            raise ValueError("start array has the wrong shape")
        p = np.clip(p, 0.0, a)
    n = net.n_homes
    sensitivity = _local_matrix(v0, net)
    voltage_v: np.ndarray | None = None
    last_bad = float("inf")
    for _outer in range(max_outer):
        voltage = solve_year_flow(p - b, v0, network=net, initial=voltage_v)
        voltage_v = voltage
        residual = np.abs(voltage) - limit
        breach = np.where(p > 0.5, residual, -np.inf)
        room = np.where(a - p > 0.5, -residual, -np.inf)
        last_bad = max(float(np.max(breach)), float(np.max(room)), 0.0)
        if last_bad < tolerance:
            return p
        q = p.copy()
        for _sweep in range(400):
            step = 0.0
            for i in range(n):
                updated = np.clip(q[:, i] - residual[:, i] / sensitivity[i, i], 0.0, a[:, i])
                delta = updated - q[:, i]
                if np.any(delta):
                    residual = residual + delta[:, None] * sensitivity[:, i][None, :]
                    q[:, i] = updated
                    value = float(np.max(np.abs(delta)))
                    if value > step:
                        step = value
            if step < 0.01:
                break
        p = q
    raise RuntimeError(
        f"local trimming did not converge: largest breach or unused room "
        f"{last_bad:.3g} V"
    )


def trim_local(
    available: np.ndarray,
    load: np.ndarray,
    v0: float = DEFAULT_VOLTAGE_V,
    *,
    network: Network | None = None,
    limit: float = LIMIT_V,
    tolerance: float = LOCAL_TOLERANCE_V,
    max_outer: int = 40,
    start: str | np.ndarray = "full",
) -> np.ndarray:
    """Trim each inverter locally until its own voltage is at most ``limit``.

    ``available`` and ``load`` have shape ``(T, 55)`` in W.  Returns the
    trimmed export ``P`` with ``0 <= P <= available``.  Every inverter below
    the limit gives all it has, and every trimmed inverter sits at the limit
    (complementarity).  The linear sensitivity model is corrected with the
    exact power flow after each projected Gauss-Seidel pass; the loop stops
    when the largest breach or unused room is below ``tolerance`` volts and
    raises :class:`RuntimeError` otherwise.
    """
    net = default_network() if network is None else network
    return _trim_local(
        available,
        load,
        float(v0),
        net,
        float(limit),
        float(tolerance),
        int(max_outer),
        start,
    )


def trim_equal(
    available: np.ndarray,
    load: np.ndarray,
    v0: float = DEFAULT_VOLTAGE_V,
    *,
    network: Network | None = None,
    limit: float = LIMIT_V,
    iterations: int = EQUAL_ITERATIONS,
) -> np.ndarray:
    """Run all roofs at one common share of available power, the largest safe.

    The share is found by bisection in ``[0, 1]`` so that every home stays at
    or below ``limit``.  With no half hours exceeding the limit, all available
    power is returned unchanged.
    """
    a, b = _check_trim_inputs(available, load)
    if a.shape[0] == 0:
        return a.copy()
    net = default_network() if network is None else network
    full = np.max(
        np.abs(solve_year_flow(a - b, v0, network=net)), axis=1
    ) <= limit
    if np.all(full):
        return a.copy()
    low = np.where(full, 1.0, 0.0)
    high = np.ones(a.shape[0], dtype=float)
    for _ in range(int(iterations)):
        middle = 0.5 * (low + high)
        voltage = solve_year_flow(a * middle[:, None] - b, v0, network=net)
        bad = np.max(np.abs(voltage), axis=1) > limit
        high = np.where(bad, middle, high)
        low = np.where(bad, low, middle)
    return a * low[:, None]


def year_summary(
    k: int,
    v0: float = DEFAULT_VOLTAGE_V,
    *,
    power: np.ndarray | None = None,
    network: Network | None = None,
    limit: float = LIMIT_V,
    daylight_w: float = 50.0,
) -> dict[str, object]:
    """Summarise one year for street ``k`` at busbar voltage ``v0``.

    ``power`` is optional half-hourly solar power per roof in W; by default
    the real 2013 weather is used.  The returned dictionary gives the highest
    daylight voltage with all roofs, half hours over the limit, energy lost
    under local and equal trimming as percentages of the annual solar energy,
    the worst home's loss, counts of homes losing over 0.1 % and over 5 %,
    and the lowest no-solar voltage of the year.
    """
    net = default_network() if network is None else network
    if power is None:
        pv = solar_power() * 1000.0
    else:
        pv = np.asarray(power, dtype=float)
    if pv.shape != (HALF_HOURS_PER_YEAR,):
        raise ValueError(f"power must have shape ({HALF_HOURS_PER_YEAR},)")
    loads = street_loads(k)
    available = np.repeat(pv[:, None], net.n_homes, axis=1)
    daylight = pv > float(daylight_w)
    if np.any(daylight):
        day_voltage = np.abs(
            solve_year_flow(available[daylight] - loads[daylight], v0, network=net)
        )
        max_voltage = float(np.max(day_voltage))
        hot = np.flatnonzero(daylight)[np.max(day_voltage, axis=1) > limit]
    else:
        max_voltage = 0.0
        hot = np.empty(0, dtype=int)
    a_hot = available[hot]
    b_hot = loads[hot]
    if hot.size:
        p_local = trim_local(a_hot, b_hot, v0, network=net, limit=limit)
        p_equal = trim_equal(a_hot, b_hot, v0, network=net, limit=limit)
    else:
        p_local = a_hot.copy()
        p_equal = a_hot.copy()
    annual = float(np.sum(pv))
    home_loss = (a_hot - p_local).sum(axis=0) / annual
    local_loss = 100.0 * float(np.mean(home_loss))
    worst_loss = 100.0 * float(np.max(home_loss))
    worst_home = int(np.argmax(home_loss)) + 1
    equal_loss = 100.0 * float((a_hot - p_equal).sum()) / annual / net.n_homes
    no_solar = np.abs(solve_year_flow(-loads, v0, network=net))
    return {
        "street": int(k),
        "V0": float(v0),
        "maxv": max_voltage,
        "hours": 0.5 * float(hot.size),
        "local": local_loss,
        "worst": worst_loss,
        "worst_home": worst_home,
        "touched": int(np.sum(home_loss > 0.001)),
        "over5": int(np.sum(home_loss > 0.05)),
        "equal": equal_loss,
        "vmin": float(np.min(no_solar)),
        "home_loss_pct": (100.0 * home_loss).tolist(),
    }
