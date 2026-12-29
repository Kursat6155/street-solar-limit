"""Run the deterministic study and write results/study.json.

Usage::

    python examples/run_study.py

The script uses at most four worker processes and no network access.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from streetsolar.study import run_study  # noqa: E402


def main() -> None:
    started = time.perf_counter()
    study = run_study(workers=4)
    output = REPO_ROOT / "results" / "study.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(study, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    elapsed = time.perf_counter() - started
    base = study["base_case"]
    print(f"Wrote {output}")
    print(
        "Base case: "
        f"safe anywhere {base['safe_anywhere']}, "
        f"worst seven {base['worst_seven']['max_v']:.3f} V, "
        f"best found at least {base['best_choice']['n']}"
    )
    print(f"Elapsed: {elapsed:.1f} s")


if __name__ == "__main__":
    main()
