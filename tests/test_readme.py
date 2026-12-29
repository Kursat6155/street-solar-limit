import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_length_and_figures_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(readme.splitlines()) <= 170
    for stem in ("hero", "probability", "measures", "year_loss", "year_fairness"):
        path = ROOT / "docs" / "img" / f"{stem}.png"
        assert path.is_file()
        assert path.stat().st_size > 10_000
    assert (
        "**[▶ Run the live simulation]"
        "(https://kursat6155.github.io/street-solar-limit/)**" in readme
    )
    assert "Seven can be too many. Fifty-one can be fine." in readme


def test_readme_quickstart_runs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"## Quickstart\s+```python\n(.*?)```", readme, re.DOTALL)
    assert match is not None
    code = match.group(1)
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path if not existing else src_path + os.pathsep + existing
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    output = completed.stdout
    assert "no PV max: 239.859 V" in output
    assert "all 55 roofs max: 256.334 V" in output
    assert "safe anywhere: 6 roofs" in output
    assert "worst seven: (38, 40, 41, 44, 45, 50, 53) 253.884 V" in output


def test_required_repository_files_exist():
    for relative in (
        "pyproject.toml",
        "LICENSE",
        "CITATION.cff",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        ".gitignore",
        ".github/workflows/ci.yml",
        ".github/ISSUE_TEMPLATE/bug_report.md",
        ".github/ISSUE_TEMPLATE/feature_request.md",
        "docs/METHOD.md",
        "src/streetsolar/data/feeder.json",
        "src/streetsolar/data/LICENSE-pandapower.txt",
    ):
        assert (ROOT / relative).is_file(), relative
