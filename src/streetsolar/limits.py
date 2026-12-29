"""Voltage-limit calculations for rooftop solar on one low-voltage street.

The public entry points are :func:`safe_anywhere`, :func:`best_choice`, and
:func:`prove_maximum`.  They share a small exact fixed-point power flow and a
linearised screening model.  The base case parameters are assumptions, not
measurements: 240.18 V phase-to-neutral busbar voltage, 3,680 W export per
solar roof at unity power factor, 300 W daytime load per home, and a 253 V
limit checked at all homes.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .feeder import (
    Network,
    default_network,
    phase_units,
    solve_fixed_point,
    solve_fixed_point_batch,
)

DEFAULT_V0_V = 240.18
DEFAULT_PV_W = 3680.0
DEFAULT_LOAD_W = 300.0
DEFAULT_LIMIT_V = 253.0
DEFAULT_TOL_V = 1e-9
DEFAULT_PV_PF = 1.0


@dataclass(frozen=True)
class Case:
    """Parameters of one study case."""

    v0: float = DEFAULT_V0_V
    pv_w: float = DEFAULT_PV_W
    load_w: float = DEFAULT_LOAD_W
    limit_v: float = DEFAULT_LIMIT_V
    pv_pf: float = DEFAULT_PV_PF
    three_phase: bool = False

    def __post_init__(self) -> None:
        if self.v0 <= 0.0:
            raise ValueError("v0 must be positive")
        if self.pv_w < 0.0:
            raise ValueError("pv_w must be non-negative")
        if self.load_w < 0.0:
            raise ValueError("load_w must be non-negative")
        if self.limit_v <= 0.0:
            raise ValueError("limit_v must be positive")
        if not 0.0 < self.pv_pf <= 1.0:
            raise ValueError("pv_pf must be in (0, 1]; use 1.0 for unity power factor")


@dataclass(frozen=True)
class LinearModel:
    """First-order voltage model around the no-PV exact solution."""

    base_v: np.ndarray
    coeff_v: np.ndarray
    voltage_reference: float
    case: Case
    n_nodes: int
    n_roofs: int


@dataclass(frozen=True)
class SafeResult:
    """Detailed result of :func:`safe_anywhere`."""

    n: int
    first_failing_n: int | None
    worst_safe_v: float | None
    worst_safe_homes: tuple[int, ...] | None
    worst_failing_v: float | None
    worst_failing_homes: tuple[int, ...] | None


@dataclass(frozen=True)
class BestResult:
    """Detailed result of :func:`best_choice`."""

    n: int
    homes: tuple[int, ...]
    max_voltage_v: float
    milp_n: int

    def __int__(self) -> int:
        return self.n


@dataclass(frozen=True)
class ChoiceStats:
    """Exhaustive statistics for all choices with a fixed number of roofs."""

    n_roofs: int
    choices: int
    fit_count: int
    lowest_max_v: float
    lowest_max_homes: tuple[int, ...]
    lowest_max_non_solar_homes: tuple[int, ...]


@dataclass(frozen=True)
class ProofResult:
    """Result of :func:`prove_maximum`."""

    maximum: int
    proven: bool
    lower_bound: int
    checked: dict[int, ChoiceStats]

    def __int__(self) -> int:
        return self.maximum


@dataclass(frozen=True)
class AdoptionResult:
    """Percentiles of roofs before the first violation in random adoption."""

    orders: int
    seed: int
    p5: float
    p50: float
    p95: float


def _resolve_case(
    case: Case | None,
    *,
    v0: float,
    pv_w: float,
    load_w: float,
    limit_v: float,
    pv_pf: float,
    three_phase: bool,
) -> Case:
    if case is not None:
        return case
    return Case(
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )


def _resolve_network(network: Network | None) -> Network:
    return default_network() if network is None else network


def _as_flags(roofs: Iterable[Any], n_homes: int) -> np.ndarray:
    array = np.asarray(roofs, dtype=float)
    if array.shape != (n_homes,):
        raise ValueError(f"roof flags must have shape ({n_homes},), got {array.shape}")
    if not np.all((array == 0.0) | (array == 1.0)):
        raise ValueError("roof flags must contain only 0 and 1 (or booleans)")
    return array


def flags_for_homes(home_numbers: Iterable[int], n_homes: int = 55) -> np.ndarray:
    """Return a 0/1 roof vector for 1-based home numbers.

    Home numbers follow the order in the feeder data, so home 1 is the first
    entry of ``homes`` and home 55 the last.  Duplicate numbers are rejected.
    """
    flags = np.zeros(n_homes, dtype=float)
    seen: set[int] = set()
    for number in home_numbers:
        value = int(number)
        if value < 1 or value > n_homes:
            raise ValueError(f"home number must be between 1 and {n_homes}, got {value}")
        if value in seen:
            raise ValueError(f"duplicate home number {value}")
        seen.add(value)
        flags[value - 1] = 1.0
    return flags


def homes_from_flags(flags: Sequence[Any]) -> tuple[int, ...]:
    """Return sorted 1-based home numbers whose flags are non-zero."""
    array = np.asarray(flags)
    return tuple(int(index) + 1 for index in np.flatnonzero(array))


def _reactive_power(case: Case) -> float:
    """Return the reactive injection of a PV roof in var (negative when absorbing)."""
    if case.pv_pf >= 1.0:
        return 0.0
    return -case.pv_w * math.tan(math.acos(case.pv_pf))


def _system_for_flags(
    network: Network, flags: np.ndarray, case: Case
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(M, E, S_batch)`` for a batch of roof vectors."""
    flags = np.asarray(flags, dtype=float)
    n = network.n_homes
    batch = flags.shape[0]
    q = _reactive_power(case)
    delta_s = complex(case.pv_w, q)

    if case.three_phase:
        source_units = np.tile(phase_units(), n)
        source = case.v0 * source_units
        s3 = np.empty((batch, n, 3), dtype=complex)
        s3[:] = (delta_s / 3.0) * flags[:, :, None]
        home_index = np.arange(n)
        s3[:, home_index, network.phase_indices] -= case.load_w
        return (
            network.transfer_three_phase,
            source,
            s3.reshape(batch, 3 * n),
        )

    source = case.v0 * phase_units()[network.phase_indices]
    injections = delta_s * flags - case.load_w
    return network.transfer, source, injections.astype(complex)


def exact_voltages(
    network: Network | None = None,
    roofs: Iterable[Any] = (),
    case: Case | None = None,
    *,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
    tol: float = DEFAULT_TOL_V,
) -> np.ndarray:
    """Solve exact complex voltages for one roof choice.

    For a single-phase case the result has 55 entries in home order.  For a
    three-phase-inverter case it has 165 entries in home-major order
    ``[home1_A, home1_B, home1_C, home2_A, ...]``.
    """
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    flags = _as_flags(roofs, net.n_homes)[None, :]
    matrix, source, injections = _system_for_flags(net, flags, resolved)
    voltage = solve_fixed_point(
        matrix, source, injections[0], tol=tol, max_iter=200
    )
    return voltage


def exact_max_voltage(
    network: Network | None = None,
    roofs: Iterable[Any] = (),
    case: Case | None = None,
    *,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
) -> float:
    """Return the largest voltage magnitude among the checked phases."""
    return float(np.max(np.abs(exact_voltages(
        network,
        roofs,
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    ))))


def _exact_max_batch(
    network: Network,
    flags: np.ndarray,
    case: Case,
    *,
    chunk_size: int = 60000,
) -> np.ndarray:
    """Return exact maximum voltage magnitude for each row of ``flags``."""
    flags = np.asarray(flags, dtype=float)
    if flags.ndim != 2 or flags.shape[1] != network.n_homes:
        raise ValueError(f"flags must have shape (batch, {network.n_homes})")
    batch = flags.shape[0]
    result = np.empty(batch, dtype=float)
    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)
        chunk = flags[start:stop]
        matrix, source, injections = _system_for_flags(network, chunk, case)
        voltage = solve_fixed_point_batch(
            matrix, source, injections, tol=DEFAULT_TOL_V, max_iter=200
        )
        result[start:stop] = np.max(np.abs(voltage), axis=1)
    return result


def linear_model(
    network: Network | None = None,
    case: Case | None = None,
    *,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
) -> LinearModel:
    """Build the linear voltage screen around the exact no-PV solution.

    ``base_v`` is the exact no-PV voltage magnitude at each checked node.
    ``coeff_v[i, j]`` is the change in magnitude at node ``i`` per roof at
    home ``j``, with sensitivities evaluated at the lowest no-PV voltage
    magnitude in the case.  About two thirds of the coefficients are negative
    because a roof on one phase raises the other two phases through the
    shared neutral.
    """
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    n = net.n_homes
    zero_flags = np.zeros((1, n), dtype=float)
    matrix, source, base_injections = _system_for_flags(net, zero_flags, resolved)
    base_voltage = solve_fixed_point(
        matrix, source, base_injections[0], tol=DEFAULT_TOL_V, max_iter=200
    )
    base_v = np.abs(base_voltage)
    voltage_reference = float(np.min(base_v))

    q = _reactive_power(resolved)
    delta_s = complex(resolved.pv_w, q)

    if resolved.three_phase:
        units = np.tile(phase_units(), n)
        injection_nodes = np.zeros((3 * n, n), dtype=complex)
        phase = phase_units()
        for roof in range(n):
            injection_nodes[3 * roof : 3 * roof + 3, roof] = phase * np.conj(
                delta_s / 3.0
            )
        coeff = np.real(
            np.conj(units)[:, None] * (matrix @ injection_nodes)
        ) / voltage_reference
    else:
        units = phase_units()[net.phase_indices]
        coeff = np.real(
            np.conj(units)[:, None]
            * matrix
            * (units * np.conj(delta_s))[None, :]
        ) / voltage_reference

    return LinearModel(
        base_v=base_v,
        coeff_v=np.asarray(coeff, dtype=float),
        voltage_reference=voltage_reference,
        case=resolved,
        n_nodes=base_v.size,
        n_roofs=n,
    )


def predicted_max_voltages(model: LinearModel, flags: np.ndarray) -> np.ndarray:
    """Return linear-model predicted maximum node voltage for each roof row."""
    flags = np.asarray(flags, dtype=float)
    if flags.ndim == 1:
        flags = flags[None, :]
    predicted = model.base_v[None, :] + flags @ model.coeff_v.T
    return np.max(predicted, axis=1)


def _candidate_sets(model: LinearModel, n_roofs: int) -> set[tuple[int, ...]]:
    """Enumerate roof sets whose linear voltage screen can exceed the limit.

    When ``n_roofs`` is closer to the number of homes than to zero, the
    recursion works on the small non-solar complement instead of the large
    selected set.  This keeps the screening fast near full adoption.
    """
    n = model.n_roofs
    limit = model.case.limit_v
    use_complement = n_roofs > n // 2
    candidates: set[tuple[int, ...]] = set()
    complements: set[tuple[int, ...]] = set()

    for node in range(model.n_nodes):
        row = model.coeff_v[node]
        base = float(model.base_v[node])
        threshold = limit - base
        total_all = float(np.sum(row))

        if use_complement:
            complement_size = n - n_roofs
            ascending_order = np.argsort(row, kind="stable")
            ascending_values = row[ascending_order]
            excluded = float(np.sum(ascending_values[:complement_size]))
            if total_all - excluded <= threshold:
                continue
            prefix = np.concatenate(([0.0], np.cumsum(ascending_values)))
            complement_threshold = base + total_all - limit

            def recurse_complement(
                start: int,
                left: int,
                partial: float,
                chosen: list[int],
            ) -> None:
                if left == 0:
                    if base + total_all - partial > limit:
                        complements.add(tuple(sorted(chosen)))
                    return
                last = n - left
                for position in range(start, last + 1):
                    smallest = (
                        partial
                        + float(ascending_values[position])
                        + float(prefix[position + left] - prefix[position + 1])
                    )
                    if smallest >= complement_threshold:
                        break
                    recurse_complement(
                        position + 1,
                        left - 1,
                        partial + float(ascending_values[position]),
                        chosen + [int(ascending_order[position])],
                    )

            recurse_complement(0, complement_size, 0.0, [])
        else:
            descending_order = np.argsort(-row, kind="stable")
            descending_values = row[descending_order]
            if float(np.sum(descending_values[:n_roofs])) <= threshold:
                continue
            prefix = np.concatenate(([0.0], np.cumsum(descending_values)))

            def recurse(
                start: int,
                left: int,
                total: float,
                chosen: list[int],
            ) -> None:
                if left == 0:
                    if total > threshold:
                        candidates.add(tuple(sorted(chosen)))
                    return
                last = n - left
                for position in range(start, last + 1):
                    best_possible = (
                        total
                        + float(descending_values[position])
                        + float(prefix[position + left] - prefix[position + 1])
                    )
                    if best_possible <= threshold:
                        break
                    recurse(
                        position + 1,
                        left - 1,
                        total + float(descending_values[position]),
                        chosen + [int(descending_order[position])],
                    )

            recurse(0, n_roofs, 0.0, [])

    if complements:
        all_indices = set(range(n))
        for complement in complements:
            selected = all_indices.difference(complement)
            candidates.add(tuple(sorted(selected)))
    return candidates


def _flags_rows_from_sets(candidate_sets: Sequence[tuple[int, ...]], n: int) -> np.ndarray:
    flags = np.zeros((len(candidate_sets), n), dtype=float)
    for row_index, chosen in enumerate(candidate_sets):
        if chosen:
            flags[row_index, np.fromiter(chosen, dtype=int)] = 1.0
    return flags


def safe_anywhere(
    network: Network | None = None,
    case: Case | None = None,
    *,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
    detailed: bool = False,
) -> int | SafeResult:
    """Return the largest ``N`` such that every choice of ``N`` homes fits.

    The check screens every roof set with the linear model evaluated at the
    lowest no-PV voltage.  Sets whose linear prediction can exceed the limit
    are solved with the exact fixed-point flow.  Returns ``-1`` if even the
    no-PV case exceeds the limit.
    """
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    model = linear_model(net, resolved)
    limit = resolved.limit_v
    n = net.n_homes
    baseline_max = float(np.max(model.base_v))
    if baseline_max > limit:
        result = SafeResult(-1, 0, None, None, baseline_max, ())
        return result if detailed else result.n

    worst_safe_v: float | None = None
    worst_safe_homes: tuple[int, ...] | None = None

    # For balanced three-phase inverters the candidate voltages at high roof
    # counts sit close to the limit.  Raising the screening reference voltage
    # keeps the exact candidate list small; the most optimistic linear sets are
    # also tested directly before any candidate list is enumerated.
    screen_model = model
    if resolved.three_phase:
        screen_reference = max(model.voltage_reference, resolved.limit_v - 5.0)
        if screen_reference > model.voltage_reference:
            screen_model = LinearModel(
                base_v=model.base_v,
                coeff_v=model.coeff_v
                * (model.voltage_reference / screen_reference),
                voltage_reference=screen_reference,
                case=model.case,
                n_nodes=model.n_nodes,
                n_roofs=model.n_roofs,
            )

    descending = np.sort(model.coeff_v, axis=1)[:, ::-1]
    cumulative = np.cumsum(descending, axis=1)

    for n_roofs in range(1, n + 1):
        conservative_top = float(
            np.max(model.base_v + cumulative[:, n_roofs - 1])
        )
        if conservative_top <= limit:
            continue

        if resolved.three_phase:
            top_sets: set[tuple[int, ...]] = set()
            for node in range(model.n_nodes):
                if float(model.base_v[node] + cumulative[node, n_roofs - 1]) <= limit:
                    continue
                order = np.argsort(-model.coeff_v[node], kind="stable")
                top_sets.add(tuple(sorted(int(index) for index in order[:n_roofs])))
            top_ordered = sorted(top_sets)
            top_flags = _flags_rows_from_sets(top_ordered, n)
            top_maxima = _exact_max_batch(net, top_flags, resolved)
            top_worst = int(np.argmax(top_maxima))
            top_worst_v = float(top_maxima[top_worst])
            if top_worst_v > limit:
                worst_homes = tuple(
                    index + 1 for index in top_ordered[top_worst]
                )
                result = SafeResult(
                    n=n_roofs - 1,
                    first_failing_n=n_roofs,
                    worst_safe_v=worst_safe_v,
                    worst_safe_homes=worst_safe_homes,
                    worst_failing_v=top_worst_v,
                    worst_failing_homes=worst_homes,
                )
                return result if detailed else result.n
            if worst_safe_v is None or top_worst_v > worst_safe_v:
                worst_safe_v = top_worst_v
                worst_safe_homes = tuple(
                    index + 1 for index in top_ordered[top_worst]
                )

        candidates = _candidate_sets(screen_model, n_roofs)
        if not candidates:
            continue
        ordered = sorted(candidates)
        flags = _flags_rows_from_sets(ordered, n)
        maxima = _exact_max_batch(net, flags, resolved)
        worst_index = int(np.argmax(maxima))
        worst_v = float(maxima[worst_index])
        worst_homes = tuple(index + 1 for index in ordered[worst_index])
        if worst_v > limit:
            result = SafeResult(
                n=n_roofs - 1,
                first_failing_n=n_roofs,
                worst_safe_v=worst_safe_v,
                worst_safe_homes=worst_safe_homes,
                worst_failing_v=worst_v,
                worst_failing_homes=worst_homes,
            )
            return result if detailed else result.n
        if worst_safe_v is None or worst_v > worst_safe_v:
            worst_safe_v = worst_v
            worst_safe_homes = worst_homes

    result = SafeResult(n, None, worst_safe_v, worst_safe_homes, None, None)
    return result if detailed else result.n


def _solve_milp_linear(model: LinearModel, *, node_limit: int = 5) -> np.ndarray:
    """Solve the binary linear-model optimisation with SciPy/HiGHS."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "scipy is required for best_choice(); install the 'study' extra"
        ) from exc

    n = model.n_roofs
    b = model.base_v
    c_matrix = model.coeff_v
    limit = model.case.limit_v
    result = milp(
        c=-np.ones(n, dtype=float),
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(c_matrix, -np.inf, limit - b),
        options={"node_limit": node_limit, "mip_rel_gap": 0.0},
    )
    if result.x is None:
        return np.zeros(n, dtype=float)
    return np.rint(result.x).astype(float).clip(0.0, 1.0)


def _greedy_add(
    network: Network,
    x: np.ndarray,
    case: Case,
) -> np.ndarray:
    """Repeatedly add the feasible single roof that gives the lowest maximum voltage."""
    limit = case.limit_v
    current = x.copy()
    while True:
        missing = np.flatnonzero(current == 0.0)
        if missing.size == 0:
            return current
        trials = np.tile(current, (missing.size, 1))
        trials[np.arange(missing.size), missing] = 1.0
        maxima = _exact_max_batch(network, trials, case)
        feasible = np.flatnonzero(maxima <= limit)
        if feasible.size == 0:
            return current
        choice = int(feasible[np.argmin(maxima[feasible])])
        current = trials[choice].copy()


def _best_choice_flags(
    network: Network,
    model: LinearModel,
    case: Case,
) -> tuple[np.ndarray, int]:
    """MILP seed followed by exact-flow add and swap local search."""
    n = network.n_homes
    limit = case.limit_v
    x = _solve_milp_linear(model)
    milp_n = int(np.sum(x))
    max_v = float(_exact_max_batch(network, x[None, :], case)[0])

    # Repair the MILP solution if the exact flow exceeds the limit.
    while max_v > limit:
        selected = np.flatnonzero(x == 1.0)
        if selected.size == 0:
            break
        trials = np.tile(x, (selected.size, 1))
        trials[np.arange(selected.size), selected] = 0.0
        maxima = _exact_max_batch(network, trials, case)
        pick = int(np.argmin(maxima))
        x = trials[pick].copy()
        max_v = float(maxima[pick])

    x = _greedy_add(network, x, case)
    best = x.copy()
    best_max = float(_exact_max_batch(network, best[None, :], case)[0])

    # Exact-flow improvement: one-for-two exchanges (a swap followed by an add).
    for _ in range(8):
        selected = np.flatnonzero(best == 1.0)
        missing = np.flatnonzero(best == 0.0)
        if selected.size == 0 or missing.size < 2:
            break
        remove_options = selected.tolist()
        add_options = list(itertools.combinations(missing.tolist(), 2))
        trials = np.tile(best, (len(remove_options) * len(add_options), 1))
        row = 0
        for removed in remove_options:
            for added_a, added_b in add_options:
                trials[row, removed] = 0.0
                trials[row, added_a] = 1.0
                trials[row, added_b] = 1.0
                row += 1
        maxima = _exact_max_batch(network, trials, case)
        feasible = np.flatnonzero(maxima <= limit)
        if feasible.size == 0:
            break
        pick = int(feasible[np.argmin(maxima[feasible])])
        candidate = _greedy_add(network, trials[pick], case)
        candidate_max = float(_exact_max_batch(network, candidate[None, :], case)[0])
        if int(np.sum(candidate)) <= int(np.sum(best)):
            break
        best = candidate
        best_max = candidate_max

    # If a swap opens room for another roof, follow it deterministically.
    if int(np.sum(best)) < n:
        visited = {tuple(best.astype(int).tolist())}
        for _ in range(6):
            selected = np.flatnonzero(best == 1.0)
            missing = np.flatnonzero(best == 0.0)
            if selected.size == 0 or missing.size == 0:
                break
            pairs = [(int(a), int(b)) for a in selected for b in missing]
            trials = np.tile(best, (len(pairs), 1))
            for row, (removed, added) in enumerate(pairs):
                trials[row, removed] = 0.0
                trials[row, added] = 1.0
            maxima = _exact_max_batch(network, trials, case)
            feasible = np.flatnonzero(maxima <= limit)
            if feasible.size == 0:
                break
            order = feasible[np.argsort(maxima[feasible], kind="stable")]
            moved = False
            for row in order[:5]:
                trial_flag = trials[int(row)]
                with_add = _greedy_add(network, trial_flag, case)
                count = int(np.sum(with_add))
                if count > int(np.sum(best)):
                    best = with_add
                    best_max = float(
                        _exact_max_batch(network, best[None, :], case)[0]
                    )
                    moved = True
                    break
                key = tuple(trial_flag.astype(int).tolist())
                if key not in visited:
                    visited.add(key)
                    best = trial_flag
                    best_max = float(maxima[int(row)])
                    moved = True
                    break
            if not moved or int(np.sum(best)) < n and best_max <= limit:
                break

    # With the roof count fixed, try swaps that lower the maximum voltage.
    for _ in range(12):
        selected = np.flatnonzero(best == 1.0)
        missing = np.flatnonzero(best == 0.0)
        if selected.size == 0 or missing.size == 0:
            break
        pairs = [(int(a), int(b)) for a in selected for b in missing]
        trials = np.tile(best, (len(pairs), 1))
        for row, (removed, added) in enumerate(pairs):
            trials[row, removed] = 0.0
            trials[row, added] = 1.0
        maxima = _exact_max_batch(network, trials, case)
        feasible = np.flatnonzero(maxima <= limit)
        if feasible.size == 0:
            break
        pick = int(feasible[np.argmin(maxima[feasible])])
        if float(maxima[pick]) < best_max - 1e-9:
            best = trials[pick].copy()
            best_max = float(maxima[pick])
        else:
            break

    return best, milp_n


def best_choice(
    network: Network | None = None,
    case: Case | None = None,
    *,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
    detailed: bool = False,
) -> int | BestResult:
    """Find a good roof choice and return its count (an ``at least`` result).

    The sequence is: solve the binary linear-model problem with SciPy MILP,
    evaluate the exact flow, repair it if needed, then add or swap homes with
    the exact flow.  ``detailed=True`` returns the chosen homes and exact
    maximum voltage.
    """
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    model = linear_model(net, resolved)
    flags, milp_n = _best_choice_flags(net, model, resolved)
    max_v = float(_exact_max_batch(net, flags[None, :], resolved)[0])
    result = BestResult(
        n=int(np.sum(flags)),
        homes=homes_from_flags(flags),
        max_voltage_v=max_v,
        milp_n=milp_n,
    )
    return result if detailed else result.n


def _complement_flags(combinations_array: np.ndarray, n: int) -> np.ndarray:
    batch = combinations_array.shape[0]
    flags = np.ones((batch, n), dtype=float)
    if combinations_array.shape[1] > 0:
        rows = np.arange(batch)[:, None]
        flags[rows, combinations_array] = 0.0
    return flags


def enumerate_choices(
    network: Network | None = None,
    case: Case | None = None,
    *,
    n_roofs: int,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
    chunk_size: int = 60000,
) -> ChoiceStats:
    """Enumerate all roof choices with exactly ``n_roofs`` roofs."""
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    n = net.n_homes
    if not 0 <= n_roofs <= n:
        raise ValueError(f"n_roofs must be between 0 and {n}")
    non_solar = n - n_roofs
    choices = math.comb(n, non_solar)
    fit_count = 0
    lowest_max = math.inf
    lowest_homes: tuple[int, ...] = ()
    lowest_non_solar: tuple[int, ...] = ()

    iterator = itertools.combinations(range(n), non_solar)
    while True:
        batch = list(itertools.islice(iterator, chunk_size))
        if not batch:
            break
        combos = np.array(batch, dtype=int).reshape(len(batch), non_solar)
        flags = _complement_flags(combos, n)
        maxima = _exact_max_batch(net, flags, resolved)
        fit_count += int(np.count_nonzero(maxima <= resolved.limit_v))
        index = int(np.argmin(maxima))
        if float(maxima[index]) < lowest_max:
            lowest_max = float(maxima[index])
            lowest_homes = homes_from_flags(flags[index])
            lowest_non_solar = tuple(int(i) + 1 for i in combos[index])

    return ChoiceStats(
        n_roofs=n_roofs,
        choices=choices,
        fit_count=fit_count,
        lowest_max_v=lowest_max,
        lowest_max_homes=lowest_homes,
        lowest_max_non_solar_homes=lowest_non_solar,
    )


def prove_maximum(
    network: Network | None = None,
    case: Case | None = None,
    *,
    lower_bound: int = 51,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
    chunk_size: int = 60000,
) -> ProofResult:
    """Prove a maximum roof count by enumerating all larger choices.

    ``lower_bound`` must be a feasible count found by :func:`best_choice`.
    Every choice with between ``n_homes`` and ``lower_bound + 1`` roofs is
    solved with the exact flow.  If none fits, ``maximum == lower_bound`` and
    ``proven`` is True; otherwise the largest fitting count found is returned
    with ``proven`` False because lower counts were not exhaustively checked.
    """
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    n = net.n_homes
    if not 0 <= lower_bound <= n:
        raise ValueError(f"lower_bound must be between 0 and {n}")
    checked: dict[int, ChoiceStats] = {}
    best_found = lower_bound
    for count in range(n, lower_bound, -1):
        stats = enumerate_choices(
            net,
            resolved,
            n_roofs=count,
            chunk_size=chunk_size,
        )
        checked[count] = stats
        if stats.fit_count > 0:
            best_found = max(best_found, count)
    proven = best_found == lower_bound or checked[best_found].fit_count > 0
    return ProofResult(
        maximum=best_found,
        proven=proven,
        lower_bound=lower_bound,
        checked=checked,
    )


def random_adoption(
    network: Network | None = None,
    case: Case | None = None,
    *,
    orders: int = 1000,
    seed: int = 55,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
) -> AdoptionResult:
    """Random adoption orders: roofs before the first voltage violation.

    For each of ``orders`` random permutations of the homes, roofs are added
    one at a time and the exact flow is evaluated after every addition.  The
    reported statistic for an order is the number of roofs present before the
    first violation (55 if no violation occurs).  Returns the 5th, 50th, and
    95th percentiles over all orders.
    """
    if orders < 1:
        raise ValueError("orders must be at least 1")
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    n = net.n_homes
    rng = np.random.default_rng(seed)
    counts = np.empty(orders, dtype=int)
    order_chunk = 1000
    for start in range(0, orders, order_chunk):
        stop = min(start + order_chunk, orders)
        batch_orders = stop - start
        permutations = np.array(
            [rng.permutation(n) for _ in range(batch_orders)], dtype=int
        )
        ranks = np.empty_like(permutations)
        ranks[np.arange(batch_orders)[:, None], permutations] = np.arange(n)[None, :]
        prefix_lengths = np.arange(1, n + 1)[None, :, None]
        flags = (ranks[:, None, :] < prefix_lengths).astype(float)
        maxima = _exact_max_batch(net, flags.reshape(-1, n), resolved)
        maxima = maxima.reshape(batch_orders, n)
        violated = maxima > resolved.limit_v
        has_violation = violated.any(axis=1)
        first_index = np.argmax(violated, axis=1)
        counts[start:stop] = np.where(has_violation, first_index, n)

    p5, p50, p95 = np.percentile(counts, [5.0, 50.0, 95.0])
    return AdoptionResult(
        orders=orders,
        seed=seed,
        p5=float(p5),
        p50=float(p50),
        p95=float(p95),
    )


def violation_probability(
    network: Network | None = None,
    case: Case | None = None,
    *,
    n_choices: int = 2000,
    seed: int = 55,
    v0: float = DEFAULT_V0_V,
    pv_w: float = DEFAULT_PV_W,
    load_w: float = DEFAULT_LOAD_W,
    limit_v: float = DEFAULT_LIMIT_V,
    pv_pf: float = DEFAULT_PV_PF,
    three_phase: bool = False,
) -> dict[int, float]:
    """Estimate violation probability for each roof count 0..55.

    For every count, ``n_choices`` roof sets are drawn uniformly without
    replacement and solved with the exact flow.  The result maps roof count to
    the fraction of sampled choices whose maximum voltage exceeds the limit.
    """
    if n_choices < 1:
        raise ValueError("n_choices must be at least 1")
    net = _resolve_network(network)
    resolved = _resolve_case(
        case,
        v0=v0,
        pv_w=pv_w,
        load_w=load_w,
        limit_v=limit_v,
        pv_pf=pv_pf,
        three_phase=three_phase,
    )
    n = net.n_homes
    rng = np.random.default_rng(seed)
    probabilities: dict[int, float] = {}
    limit = resolved.limit_v

    zero_flag = np.zeros((1, n), dtype=float)
    zero_max = float(_exact_max_batch(net, zero_flag, resolved)[0])
    probabilities[0] = 1.0 if zero_max > limit else 0.0
    one_flag = np.ones((1, n), dtype=float)
    one_max = float(_exact_max_batch(net, one_flag, resolved)[0])
    probabilities[n] = 1.0 if one_max > limit else 0.0

    counts_to_draw = np.arange(1, n)
    choices_flags = np.empty((counts_to_draw.size, n_choices, n), dtype=float)
    rows = np.arange(n_choices)[:, None]
    for index, n_roofs in enumerate(counts_to_draw):
        scores = rng.random((n_choices, n))
        order = np.argsort(scores, axis=1)
        flags = np.zeros((n_choices, n), dtype=float)
        flags[rows, order[:, :n_roofs]] = 1.0
        choices_flags[index] = flags
    maxima = _exact_max_batch(
        net, choices_flags.reshape(-1, n), resolved
    ).reshape(counts_to_draw.size, n_choices)
    for index, n_roofs in enumerate(counts_to_draw):
        probabilities[int(n_roofs)] = float(
            np.count_nonzero(maxima[index] > limit) / n_choices
        )
    return probabilities
