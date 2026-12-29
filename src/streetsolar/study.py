"""Deterministic study assembly for the packaged street solar model."""

from __future__ import annotations

import multiprocessing as mp
from typing import Any

import numpy as np

from .feeder import Network, default_network, rephase_by_distance
from .limits import (
    Case,
    best_choice,
    enumerate_choices,
    exact_max_voltage,
    linear_model,
    prove_maximum,
    random_adoption,
    safe_anywhere,
    violation_probability,
)

STUDY_SEED = 55
ADOPTION_ORDERS = 1000
PROBABILITY_CHOICES = 2000
STUDY_DATE = "2026-12-29"

MEASURE_NAMES = (
    "nothing",
    "busbar_2.5_percent_lower",
    "pv_pf_0.95_absorbing",
    "three_phase_inverters",
    "phases_alternating_by_distance",
)


def _v(value: float, digits: int = 3) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _p(value: float, digits: int = 4) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _network_for_spec(spec: dict[str, Any]) -> Network:
    if spec.get("rephase"):
        return rephase_by_distance(default_network())
    return default_network()


def _case_from_spec(spec: dict[str, Any]) -> Case:
    return Case(**spec["case"])


def evaluate_config(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Evaluate the three headline numbers for one configuration specification."""
    network = _network_for_spec(spec)
    case = _case_from_spec(spec)
    safe = safe_anywhere(network, case, detailed=True)
    best = best_choice(network, case, detailed=True)
    adoption = random_adoption(
        network, case, orders=ADOPTION_ORDERS, seed=STUDY_SEED
    )
    payload = {
        "safe_anywhere": int(safe.n),
        "best_found_at_least": int(best.n),
        "best_max_voltage_v": _v(best.max_voltage_v),
        "random_adoption": {
            "p5": _v(adoption.p5, 2),
            "p50": _v(adoption.p50, 2),
            "p95": _v(adoption.p95, 2),
        },
    }
    return str(spec["id"]), payload


def evaluate_base_details() -> dict[str, Any]:
    """Evaluate the base-case checks that are not part of a generic config."""
    network = default_network()
    case = Case()
    model = linear_model(network, case)
    safe = safe_anywhere(network, case, detailed=True)
    best = best_choice(network, case, detailed=True)
    proof = prove_maximum(network, case, lower_bound=best.n)
    no_pv = float(np.max(model.base_v))
    all_pv = exact_max_voltage(network, np.ones(network.n_homes), case)
    return {
        "no_pv_max_v": _v(no_pv),
        "all_pv_max_v": _v(all_pv),
        "negative_coefficient_fraction": _p(
            float(np.mean(model.coeff_v < 0.0))
        ),
        "linear_voltage_reference_v": _v(model.voltage_reference),
        "safe": {
            "n": int(safe.n),
            "worst_safe_homes": list(safe.worst_safe_homes or ()),
            "worst_safe_v": None
            if safe.worst_safe_v is None
            else _v(safe.worst_safe_v),
            "worst_failing_homes": list(safe.worst_failing_homes or ()),
            "worst_failing_v": None
            if safe.worst_failing_v is None
            else _v(safe.worst_failing_v),
        },
        "best": {
            "n": int(best.n),
            "homes": list(best.homes),
            "milp_n": int(best.milp_n),
            "max_voltage_v": _v(best.max_voltage_v),
        },
        "proof": {
            "maximum": int(proof.maximum),
            "proven": bool(proof.proven),
            "lower_bound": int(proof.lower_bound),
            "checked": {
                str(count): {
                    "choices": int(stats.choices),
                    "fit_count": int(stats.fit_count),
                    "lowest_max_v": _v(stats.lowest_max_v),
                }
                for count, stats in sorted(proof.checked.items())
            },
        },
    }


def evaluate_enumeration_51() -> dict[str, Any]:
    """Exhaustive statistics for all 51-roof choices (study only)."""
    network = default_network()
    stats = enumerate_choices(network, Case(), n_roofs=51)
    return {
        "n_roofs": 51,
        "choices": int(stats.choices),
        "fit_count": int(stats.fit_count),
        "lowest_max_v": _v(stats.lowest_max_v),
        "lowest_max_homes": list(stats.lowest_max_homes),
        "lowest_max_non_solar_homes": list(stats.lowest_max_non_solar_homes),
    }


def evaluate_probability() -> dict[str, Any]:
    """Violation probability for each roof count 0..55 in the base case."""
    probabilities = violation_probability(
        default_network(), Case(), n_choices=PROBABILITY_CHOICES, seed=STUDY_SEED
    )
    return {
        "roofs": list(range(56)),
        "violation_probability": [
            _p(probabilities[count]) for count in range(56)
        ],
        "choices_per_count": PROBABILITY_CHOICES,
        "seed": STUDY_SEED,
    }


def build_config_specs() -> list[dict[str, Any]]:
    """Return all configuration tasks for the study."""
    specs: list[dict[str, Any]] = []
    for v0 in (235.0, 237.5, 240.18, 242.5, 245.0, 247.5, 250.0):
        specs.append(
            {"id": f"v0_{v0:g}", "case": {"v0": v0}}
        )

    for v0 in (240.18, 245.0):
        specs.append(
            {
                "id": f"m_tap_{v0:g}",
                "case": {"v0": round(v0 * 0.975, 6)},
            }
        )
        specs.append(
            {
                "id": f"m_pf_{v0:g}",
                "case": {"v0": v0, "pv_pf": 0.95},
            }
        )
        specs.append(
            {
                "id": f"m_3ph_{v0:g}",
                "case": {"v0": v0, "three_phase": True},
            }
        )
        specs.append(
            {
                "id": f"m_rephase_{v0:g}",
                "rephase": True,
                "case": {"v0": v0},
            }
        )

    specs.extend(
        [
            {"id": "s_pv2500", "case": {"pv_w": 2500.0}},
            {"id": "s_pv5000", "case": {"pv_w": 5000.0}},
            {"id": "s_load0", "case": {"load_w": 0.0}},
            {"id": "s_load600", "case": {"load_w": 600.0}},
            {"id": "s_limit250", "case": {"limit_v": 250.0}},
        ]
    )
    return specs


def _base_parameters() -> dict[str, float]:
    case = Case()
    return {
        "v0": case.v0,
        "pv_w": case.pv_w,
        "load_w": case.load_w,
        "limit_v": case.limit_v,
        "pv_pf": case.pv_pf,
    }


def assemble_base_case(
    details: dict[str, Any],
    config_payload: dict[str, Any],
    enumeration: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the base-case section from its component outputs."""
    safe = details["safe"]
    best = details["best"]
    base: dict[str, Any] = {
        "parameters": _base_parameters(),
        "no_pv_max_v": details["no_pv_max_v"],
        "all_pv_max_v": details["all_pv_max_v"],
        "negative_coefficient_fraction": details["negative_coefficient_fraction"],
        "linear_voltage_reference_v": details["linear_voltage_reference_v"],
        "safe_anywhere": int(safe["n"]),
        "worst_six": {
            "homes": safe["worst_safe_homes"],
            "max_v": safe["worst_safe_v"],
        },
        "worst_seven": {
            "homes": safe["worst_failing_homes"],
            "max_v": safe["worst_failing_v"],
        },
        "best_choice": {
            "n": int(best["n"]),
            "homes": best["homes"],
            "milp_n": int(best["milp_n"]),
            "max_voltage_v": best["max_voltage_v"],
        },
        "random_adoption": config_payload["random_adoption"],
        "proof": details["proof"],
    }
    if enumeration is not None:
        base["enumeration_51"] = enumeration
    return base


def assemble_study(
    config_results: dict[str, dict[str, Any]],
    details: dict[str, Any],
    enumeration: dict[str, Any] | None,
    probability: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the complete study result in deterministic form."""
    base_config = config_results["v0_240.18"]
    base_case = assemble_base_case(details, base_config, enumeration)

    voltage_sweep = []
    for v0 in (235.0, 237.5, 240.18, 242.5, 245.0, 247.5, 250.0):
        payload = config_results[f"v0_{v0:g}"]
        voltage_sweep.append({"v0": v0, **payload})

    measure_map = {
        "nothing": "v0_{}",
        "busbar_2.5_percent_lower": "m_tap_{}",
        "pv_pf_0.95_absorbing": "m_pf_{}",
        "three_phase_inverters": "m_3ph_{}",
        "phases_alternating_by_distance": "m_rephase_{}",
    }
    measures = []
    for v0 in (240.18, 245.0):
        block: dict[str, Any] = {}
        for name in MEASURE_NAMES:
            template = measure_map[name]
            key = template.format(f"{v0:g}")
            block[name] = config_results[key]
        measures.append({"v0": v0, "measures": block})

    sensitivity_specs = [
        ("pv_2500_w", {"pv_w": 2500.0}, "s_pv2500"),
        ("pv_5000_w", {"pv_w": 5000.0}, "s_pv5000"),
        ("load_0_w", {"load_w": 0.0}, "s_load0"),
        ("load_600_w", {"load_w": 600.0}, "s_load600"),
        ("limit_250_v", {"limit_v": 250.0}, "s_limit250"),
        ("limit_253_v", {"limit_v": 253.0}, "v0_240.18"),
    ]
    sensitivity = []
    for name, overrides, key in sensitivity_specs:
        sensitivity.append(
            {"name": name, "changes": overrides, **config_results[key]}
        )

    return {
        "meta": {
            "version": "0.1.0",
            "date": STUDY_DATE,
            "seed": STUDY_SEED,
            "adoption_orders": ADOPTION_ORDERS,
            "probability_choices": PROBABILITY_CHOICES,
            "rounding": {
                "voltages_decimals": 3,
                "probabilities_decimals": 4,
                "percentiles_decimals": 2,
            },
            "homes_indexing": "1-based home numbers in data order",
            "note": (
                "All voltages and probabilities are model outputs for the stated "
                "assumed parameters; home numbers are 1-based."
            ),
        },
        "base_case": base_case,
        "voltage_sweep": voltage_sweep,
        "probability": probability,
        "measures": measures,
        "sensitivity": sensitivity,
    }


def _dispatch(task: tuple[str, Any]) -> tuple[str, Any]:
    kind = task[0]
    if kind == "config":
        key, payload = evaluate_config(task[1])
        return "config", (key, payload)
    if kind == "details":
        return "details", evaluate_base_details()
    if kind == "enum51":
        return "enum51", evaluate_enumeration_51()
    if kind == "probability":
        return "probability", evaluate_probability()
    raise ValueError(f"unknown study task kind {kind!r}")


def build_tasks() -> list[tuple[str, Any]]:
    """Build the deterministic task list consumed by :func:`run_study`."""
    tasks: list[tuple[str, Any]] = [("config", spec) for spec in build_config_specs()]
    tasks.extend([("details", None), ("enum51", None), ("probability", None)])
    return tasks


def run_study(workers: int = 4) -> dict[str, Any]:
    """Run the study, optionally with up to four worker processes."""
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    tasks = build_tasks()
    if workers == 1:
        outputs = [_dispatch(task) for task in tasks]
    else:
        context = mp.get_context("spawn")
        with context.Pool(processes=workers) as pool:
            outputs = pool.map(_dispatch, tasks)

    config_results: dict[str, dict[str, Any]] = {}
    details: dict[str, Any] | None = None
    enumeration: dict[str, Any] | None = None
    probability: dict[str, Any] | None = None
    for kind, payload in outputs:
        if kind == "config":
            key, value = payload
            config_results[key] = value
        elif kind == "details":
            details = payload
        elif kind == "enum51":
            enumeration = payload
        elif kind == "probability":
            probability = payload
    if details is None or probability is None:
        raise RuntimeError("study did not produce required results")
    return assemble_study(config_results, details, enumeration, probability)


def compute_base_case(include_enumeration: bool = True) -> dict[str, Any]:
    """Compute the base-case section directly, without a worker pool."""
    details = evaluate_base_details()
    config_key, config_payload = evaluate_config(
        {"id": "v0_240.18", "case": {"v0": 240.18}}
    )
    if config_key != "v0_240.18":
        raise RuntimeError("unexpected base configuration key")
    enumeration = evaluate_enumeration_51() if include_enumeration else None
    return assemble_base_case(details, config_payload, enumeration)
