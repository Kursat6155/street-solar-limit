import json
from pathlib import Path

from streetsolar.study import STUDY_DATE, compute_base_case

ROOT = Path(__file__).resolve().parents[1]


def test_stored_study_base_case_reproduces():
    study = json.loads((ROOT / "results" / "study.json").read_text(encoding="utf-8"))
    assert study["meta"]["date"] == STUDY_DATE
    stored_base = dict(study["base_case"])
    stored_base.pop("enumeration_51", None)
    computed = compute_base_case(include_enumeration=False)
    assert computed == stored_base
    assert study["base_case"]["no_pv_max_v"] == 239.859
    assert study["base_case"]["all_pv_max_v"] == 256.334
    assert study["base_case"]["safe_anywhere"] == 6
    assert study["base_case"]["worst_seven"]["homes"] == [
        38,
        40,
        41,
        44,
        45,
        50,
        53,
    ]
    assert study["base_case"]["worst_seven"]["max_v"] == 253.884
    assert study["base_case"]["enumeration_51"]["choices"] == 341055
    assert study["base_case"]["enumeration_51"]["fit_count"] == 358
    assert study["base_case"]["enumeration_51"]["lowest_max_v"] == 252.89


def test_stored_study_has_required_sections_and_rounded_values():
    study = json.loads((ROOT / "results" / "study.json").read_text(encoding="utf-8"))
    assert set(study) == {
        "meta",
        "base_case",
        "voltage_sweep",
        "probability",
        "measures",
        "sensitivity",
    }
    assert len(study["voltage_sweep"]) == 7
    assert len(study["probability"]["violation_probability"]) == 56
    assert len(study["measures"]) == 2
    assert len(study["sensitivity"]) == 6
    for block in study["measures"]:
        assert set(block["measures"]) == {
            "nothing",
            "busbar_2.5_percent_lower",
            "pv_pf_0.95_absorbing",
            "three_phase_inverters",
            "phases_alternating_by_distance",
        }
    for entry in study["voltage_sweep"]:
        adoption = entry["random_adoption"]
        assert 0 <= adoption["p5"] <= adoption["p50"] <= adoption["p95"] <= 55
    probs = study["probability"]["violation_probability"]
    assert probs[0] == 0.0
    assert probs[55] == 1.0
    assert all(0.0 <= value <= 1.0 for value in probs)
