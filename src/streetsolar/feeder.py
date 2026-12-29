"""Feeder data, phase-domain impedance matrices, and the fixed-point power flow.

The model is deliberately small and explicit:

* Every line segment is a three-phase element described by sequence impedances
  ``z0`` and ``z1``.  Converting them to phase quantities gives a self impedance
  ``(z0 + 2 z1) / 3`` and a mutual impedance ``(z0 - z1) / 3`` on every segment.
  The neutral is folded into these values.
* Each home is connected to one phase of one bus.  The transfer impedance
  ``M[i, j]`` between homes ``i`` and ``j`` is the sum of the phase matrix entry
  over the line segments that both paths from the busbar share.
* The low-voltage busbar is a stiff balanced source.  Homes are constant-power
  injections and the network is solved by fixed-point iteration.

All functions in this module are pure: they do not mutate their inputs and they
have no global state.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PHASES = ("A", "B", "C")
PHASE_INDEX = {phase: index for index, phase in enumerate(PHASES)}


@dataclass(frozen=True)
class Line:
    """One three-phase line segment in the radial low-voltage feeder."""

    from_bus: int
    to_bus: int
    length_km: float
    r1_ohm_per_km: float
    x1_ohm_per_km: float
    r0_ohm_per_km: float
    x0_ohm_per_km: float


@dataclass(frozen=True)
class Home:
    """One single-phase home connection, numbered from 1 in data order."""

    number: int
    bus: int
    phase: str

    @property
    def phase_index(self) -> int:
        """Return the phase as 0 (A), 1 (B), or 2 (C)."""
        return PHASE_INDEX[self.phase]


@dataclass(frozen=True)
class Feeder:
    """Parsed feeder data: a radial tree of lines and single-phase homes."""

    source: str
    busbar: int
    lines: tuple[Line, ...]
    homes: tuple[Home, ...]
    bus_xy_m: Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class Network:
    """Precomputed transfer impedances for one phase assignment of the homes."""

    feeder: Feeder
    phase_indices: np.ndarray
    shared_self: np.ndarray
    shared_mutual: np.ndarray
    transfer: np.ndarray
    transfer_three_phase: np.ndarray
    path_length_km: np.ndarray
    xy_m: np.ndarray

    @property
    def n_homes(self) -> int:
        """Number of homes in the feeder."""
        return len(self.feeder.homes)


def phase_units() -> np.ndarray:
    """Return the nominal phase phasors at 0, -120, and +120 degrees."""
    return np.exp(1j * np.deg2rad(np.array([0.0, -120.0, 120.0])))


def line_phase_matrix(line: Line) -> np.ndarray:
    """Return the 3x3 phase impedance matrix of a line segment in ohms.

    The sequence impedances are converted with

    ``Z_self = (z0 + 2 z1) / 3`` and ``Z_mutual = (z0 - z1) / 3``.

    All diagonal entries equal ``Z_self`` and all off-diagonal entries equal
    ``Z_mutual``.
    """
    length = float(line.length_km)
    z1 = complex(line.r1_ohm_per_km, line.x1_ohm_per_km) * length
    z0 = complex(line.r0_ohm_per_km, line.x0_ohm_per_km) * length
    self_z = (z0 + 2.0 * z1) / 3.0
    mutual_z = (z0 - z1) / 3.0
    matrix = np.full((3, 3), mutual_z, dtype=complex)
    np.fill_diagonal(matrix, self_z)
    return matrix


def _parse_feeder(data: Mapping[str, Any]) -> Feeder:
    """Validate a decoded JSON mapping and build a :class:`Feeder`."""
    required = ("source", "busbar", "lines", "homes", "bus_xy_m")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"feeder data is missing required keys: {', '.join(missing)}")

    lines_data = data["lines"]
    if not isinstance(lines_data, list) or not lines_data:
        raise ValueError("feeder data must contain a non-empty 'lines' list")
    lines: list[Line] = []
    for position, row in enumerate(lines_data):
        if not isinstance(row, Sequence) or len(row) != 7:
            raise ValueError(
                f"line {position} must have 7 values "
                "[from_bus, to_bus, length_km, r1, x1, r0, x0]"
            )
        from_bus, to_bus, length_km, r1, x1, r0, x0 = row
        if float(length_km) < 0.0:
            raise ValueError(f"line {position} has a negative length")
        lines.append(
            Line(
                from_bus=int(from_bus),
                to_bus=int(to_bus),
                length_km=float(length_km),
                r1_ohm_per_km=float(r1),
                x1_ohm_per_km=float(x1),
                r0_ohm_per_km=float(r0),
                x0_ohm_per_km=float(x0),
            )
        )

    homes_data = data["homes"]
    if not isinstance(homes_data, list) or not homes_data:
        raise ValueError("feeder data must contain a non-empty 'homes' list")
    homes: list[Home] = []
    for position, row in enumerate(homes_data):
        if not isinstance(row, Sequence) or len(row) != 2:
            raise ValueError(f"home {position} must be [bus, phase]")
        bus, phase = row
        if phase not in PHASE_INDEX:
            raise ValueError(f"home {position + 1} has unknown phase {phase!r}")
        homes.append(Home(number=position + 1, bus=int(bus), phase=str(phase)))

    bus_xy_raw = data["bus_xy_m"]
    if not isinstance(bus_xy_raw, Mapping):
        raise ValueError("'bus_xy_m' must be a mapping from bus to [x, y]")
    bus_xy: dict[str, tuple[float, float]] = {}
    for key, value in bus_xy_raw.items():
        if not isinstance(value, Sequence) or len(value) != 2:
            raise ValueError(f"bus coordinate {key!r} must be [x, y]")
        bus_xy[str(key)] = (float(value[0]), float(value[1]))

    busbar = int(data["busbar"])
    feeder = Feeder(
        source=str(data["source"]),
        busbar=busbar,
        lines=tuple(lines),
        homes=tuple(homes),
        bus_xy_m=bus_xy,
    )

    # Validate the radial tree early so every later lookup is well defined.
    parent = _parent_map(feeder)
    for home in feeder.homes:
        if home.bus not in parent:
            raise ValueError(f"home {home.number} is on unknown bus {home.bus}")
        if str(home.bus) not in bus_xy:
            raise ValueError(f"home {home.number} bus {home.bus} has no coordinates")
    return feeder


def _parent_map(feeder: Feeder) -> dict[int, tuple[int | None, int | None]]:
    """Return ``bus -> (parent_bus, incoming_line_index)`` for the tree."""
    children: dict[int, list[tuple[int, int]]] = {}
    for index, line in enumerate(feeder.lines):
        children.setdefault(line.from_bus, []).append((line.to_bus, index))

    parent: dict[int, tuple[int | None, int | None]] = {feeder.busbar: (None, None)}
    queue: deque[int] = deque([feeder.busbar])
    visited_edges = 0
    while queue:
        bus = queue.popleft()
        for child, edge_index in children.get(bus, []):
            if child in parent:
                raise ValueError(f"bus {child} is reached more than once; feeder is not a tree")
            parent[child] = (bus, edge_index)
            visited_edges += 1
            queue.append(child)

    all_buses = {feeder.busbar}
    for line in feeder.lines:
        all_buses.add(line.from_bus)
        all_buses.add(line.to_bus)
    if visited_edges != len(feeder.lines) or len(parent) != len(all_buses):
        raise ValueError("feeder lines do not form a connected tree rooted at the busbar")
    return parent


def load_feeder(path: str | Path | None = None) -> Feeder:
    """Load the packaged feeder, or a JSON file at ``path``.

    Parameters
    ----------
    path:
        Optional path to a feeder JSON file with the same schema as the
        packaged ``feeder.json``.  When omitted, the packaged IEEE European
        Low Voltage Test Feeder copy is read with :mod:`importlib.resources`.
    """
    if path is None:
        resource = resources.files("streetsolar").joinpath("data/feeder.json")
        data = json.loads(resource.read_text(encoding="utf-8"))
    else:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"feeder file not found: {file_path}")
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"feeder file is not valid JSON: {file_path}") from exc
    if not isinstance(data, Mapping):
        raise ValueError("feeder JSON must contain an object")
    return _parse_feeder(data)


def feeder_from_dict(data: Mapping[str, Any]) -> Feeder:
    """Build and validate a :class:`Feeder` from an in-memory mapping."""
    return _parse_feeder(data)


def _normalise_phases(
    phases: Sequence[str | int] | None, homes: tuple[Home, ...]
) -> np.ndarray:
    """Convert an optional phase assignment into integer phase indices."""
    if phases is None:
        return np.array([home.phase_index for home in homes], dtype=int)
    if len(phases) != len(homes):
        raise ValueError(f"expected {len(homes)} phases, got {len(phases)}")
    indices: list[int] = []
    for value in phases:
        if isinstance(value, str):
            if value not in PHASE_INDEX:
                raise ValueError(f"unknown phase {value!r}; use A, B, or C")
            indices.append(PHASE_INDEX[value])
        else:
            index = int(value)
            if index not in (0, 1, 2):
                raise ValueError(f"phase index must be 0, 1, or 2; got {value!r}")
            indices.append(index)
    return np.array(indices, dtype=int)


def build_network(
    feeder: Feeder, phases: Sequence[str | int] | None = None
) -> Network:
    """Precompute transfer impedances for a feeder and phase assignment.

    ``phases`` optionally overrides the phase of each home in data order.  It
    accepts letters ``"A"``, ``"B"``, ``"C"`` or integer indices ``0``, ``1``,
    ``2``.
    """
    parent = _parent_map(feeder)
    n_homes = len(feeder.homes)
    phase_indices = _normalise_phases(phases, feeder.homes)

    line_self = np.empty(len(feeder.lines), dtype=complex)
    line_mutual = np.empty(len(feeder.lines), dtype=complex)
    line_lengths = np.empty(len(feeder.lines), dtype=float)
    for index, line in enumerate(feeder.lines):
        length = float(line.length_km)
        z1 = complex(line.r1_ohm_per_km, line.x1_ohm_per_km) * length
        z0 = complex(line.r0_ohm_per_km, line.x0_ohm_per_km) * length
        line_self[index] = (z0 + 2.0 * z1) / 3.0
        line_mutual[index] = (z0 - z1) / 3.0
        line_lengths[index] = length

    path_edges: list[frozenset[int]] = []
    path_length_km = np.empty(n_homes, dtype=float)
    for home in feeder.homes:
        edges: list[int] = []
        bus = home.bus
        while parent[bus][0] is not None:
            _, edge_index = parent[bus]
            assert edge_index is not None
            edges.append(edge_index)
            bus = int(parent[bus][0])
        path_edges.append(frozenset(edges))
        path_length_km[home.number - 1] = float(sum(line_lengths[e] for e in edges))

    shared_self = np.zeros((n_homes, n_homes), dtype=complex)
    shared_mutual = np.zeros((n_homes, n_homes), dtype=complex)
    for i in range(n_homes):
        for j in range(i, n_homes):
            shared = path_edges[i] & path_edges[j]
            if shared:
                index = np.fromiter(shared, dtype=int)
                self_sum = complex(np.sum(line_self[index]))
                mutual_sum = complex(np.sum(line_mutual[index]))
            else:
                self_sum = 0j
                mutual_sum = 0j
            shared_self[i, j] = shared_self[j, i] = self_sum
            shared_mutual[i, j] = shared_mutual[j, i] = mutual_sum

    same_phase = phase_indices[:, None] == phase_indices[None, :]
    transfer = np.where(same_phase, shared_self, shared_mutual)

    # Home-major ordering: node 3 * home + phase.
    blocks = np.empty((n_homes, 3, n_homes, 3), dtype=complex)
    for p in range(3):
        for q in range(3):
            blocks[:, p, :, q] = shared_self if p == q else shared_mutual
    transfer_three_phase = blocks.reshape(3 * n_homes, 3 * n_homes)

    xy = np.array(
        [feeder.bus_xy_m[str(home.bus)] for home in feeder.homes], dtype=float
    )
    return Network(
        feeder=feeder,
        phase_indices=phase_indices,
        shared_self=shared_self,
        shared_mutual=shared_mutual,
        transfer=transfer,
        transfer_three_phase=transfer_three_phase,
        path_length_km=path_length_km,
        xy_m=xy,
    )


@lru_cache(maxsize=1)
def default_network() -> Network:
    """Return the cached network for the packaged feeder and data phases."""
    return build_network(load_feeder())


def rephase_by_distance(network: Network) -> Network:
    """Return a network whose phases alternate A, B, C by distance from the busbar.

    Distance is the cumulative line length on the path from the busbar to the
    home.  Ties are broken by the home number in the data file.
    """
    order = np.lexsort((np.arange(network.n_homes), network.path_length_km))
    new_phases = np.empty(network.n_homes, dtype=int)
    new_phases[order] = np.arange(network.n_homes) % 3
    return build_network(network.feeder, phases=new_phases)


def solve_fixed_point(
    transfer: np.ndarray,
    source: np.ndarray,
    injection: np.ndarray,
    *,
    tol: float = 1e-9,
    max_iter: int = 200,
) -> np.ndarray:
    """Solve ``V = E + M conj(S / V)`` by fixed-point iteration.

    Parameters
    ----------
    transfer:
        Complex transfer impedance matrix ``M`` with shape ``(n, n)``.
    source:
        Complex open-circuit source voltages ``E`` with shape ``(n,)``.
    injection:
        Complex net power injections ``S = PV - load`` in volt-amperes with
        shape ``(n,)``.  Injection is positive when power is exported.
    tol:
        Stop when the largest voltage magnitude change is at most ``tol``
        volts.  The default is ``1e-9`` V.
    max_iter:
        Maximum number of iterations before raising :class:`RuntimeError`.
    """
    m = np.asarray(transfer, dtype=complex)
    e = np.asarray(source, dtype=complex)
    s = np.asarray(injection, dtype=complex)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("transfer matrix must be square")
    n = m.shape[0]
    if e.shape != (n,) or s.shape != (n,):
        raise ValueError(f"source and injection must have shape ({n},)")
    if tol <= 0.0:
        raise ValueError("tol must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    voltage = e.copy()
    for _ in range(max_iter):
        updated = e + m @ (np.conj(s) / np.conj(voltage))
        if float(np.max(np.abs(updated - voltage))) <= tol:
            return updated
        voltage = updated
    raise RuntimeError(
        f"fixed-point iteration did not converge within {max_iter} iterations"
    )


def solve_fixed_point_batch(
    transfer: np.ndarray,
    source: np.ndarray,
    injections: np.ndarray,
    *,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> np.ndarray:
    """Solve the fixed point for a batch of injection vectors.

    ``injections`` has shape ``(batch, n)``.  Returns complex voltages with
    shape ``(batch, n)``.  The stopping rule is the largest change across the
    whole batch, so every returned voltage is converged to ``tol`` volts.
    """
    m = np.asarray(transfer, dtype=complex)
    e = np.asarray(source, dtype=complex)
    s_all = np.asarray(injections, dtype=complex)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("transfer matrix must be square")
    n = m.shape[0]
    if e.shape != (n,):
        raise ValueError(f"source must have shape ({n},)")
    if s_all.ndim != 2 or s_all.shape[1] != n:
        raise ValueError(f"injections must have shape (batch, {n})")
    if s_all.shape[0] == 0:
        return np.empty((0, n), dtype=complex)
    if tol <= 0.0:
        raise ValueError("tol must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")

    voltage = np.broadcast_to(e, s_all.shape).astype(complex).copy()
    for _ in range(max_iter):
        updated = e[None, :] + (np.conj(s_all) / np.conj(voltage)) @ m.T
        if float(np.max(np.abs(updated - voltage))) <= tol:
            return updated
        voltage = updated
    raise RuntimeError(
        f"fixed-point iteration did not converge within {max_iter} iterations"
    )
