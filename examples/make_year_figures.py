"""Generate the two whole-year README figures from results/year.json.

Usage::

    python examples/make_year_figures.py

Outputs (150 dpi, white background, colour-blind safe palette):
``docs/img/year_loss.png`` and ``docs/img/year_fairness.png``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import streetsolar  # noqa: E402

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
BLACK = "#1A1A1A"
GRAY = "#E3E3E3"
PHASE_COLORS = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
DPI = 150


def _load_results() -> dict:
    path = REPO_ROOT / "results" / "year.json"
    if not path.is_file():
        raise SystemExit(
            "results/year.json is missing; run examples/run_year.py first"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def make_loss(results: dict) -> None:
    summary = results["summary"]
    voltages = np.array([float(key) for key in summary], dtype=float)
    order = np.argsort(voltages)
    summary = [summary[f"{v:g}"] for v in voltages[order]]
    voltages = voltages[order]

    def series(key: str, stat: str) -> np.ndarray:
        return np.array([float(block[key][stat]) for block in summary], dtype=float)

    fig, ax = plt.subplots(figsize=(9.4, 5.4), facecolor="white")
    for key, color, label in (
        ("local", BLUE, "Own trimming (each inverter)"),
        ("equal", ORANGE, "Equal cut (all roofs)"),
    ):
        median = series(key, "median")
        lower = series(key, "min")
        upper = series(key, "max")
        ax.fill_between(voltages, lower, upper, color=color, alpha=0.16, linewidth=0)
        ax.plot(
            voltages,
            median,
            color=color,
            linewidth=2.1,
            marker="o",
            markersize=5.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=label,
            zorder=3,
        )

    refusal_volts = np.array([240.18, 245.0])
    refusal_loss = np.array([100.0 * (1.0 - 51.0 / 55.0), 100.0 * (1.0 - 39.0 / 55.0)])
    ax.plot(
        refusal_volts,
        refusal_loss,
        color=GREEN,
        linewidth=1.7,
        linestyle="--",
        marker="s",
        markersize=6.2,
        markerfacecolor=GREEN,
        markeredgecolor="white",
        markeredgewidth=0.7,
        label="Refusing roofs (v0.1.0 snapshot rule)",
        zorder=4,
    )
    for voltage, loss in zip(refusal_volts, refusal_loss):
        ax.annotate(
            f"{loss:.1f} %",
            xy=(voltage, loss),
            xytext=(6, -13),
            textcoords="offset points",
            fontsize=8.6,
            color=GREEN,
            fontweight="bold",
        )

    ax.set_yscale("symlog", linthresh=0.1, linscale=0.7)
    ax.set_ylim(-0.08, 100.0)
    ax.set_yticks([0.0, 0.1, 1.0, 10.0, 100.0])
    ax.set_yticklabels(["0", "0.1", "1", "10", "100"])
    ax.set_xlim(234.0, 251.0)
    ax.set_xticks([235.0, 237.5, 240.18, 242.5, 245.0, 247.5, 250.0])
    ax.set_xticklabels(["235", "237.5", "240.18", "242.5", "245", "247.5", "250"])
    ax.set_xlabel("Busbar phase-to-neutral voltage (V)", fontsize=11)
    ax.set_ylabel("Annual solar energy lost (%)", fontsize=11)
    ax.set_title(
        "Trimming loss over one year: median and range over 20 streets",
        fontsize=12.5,
        fontweight="bold",
        color=BLACK,
        pad=10,
    )
    ax.grid(axis="both", color=GRAY, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9.2)
    fig.tight_layout()
    _save(fig, REPO_ROOT / "docs" / "img" / "year_loss.png")


def make_fairness(results: dict) -> None:
    entry = next(
        row
        for row in results["streets"]
        if int(row["street"]) == 0 and abs(float(row["V0"]) - 245.0) < 1e-9
    )
    network = streetsolar.default_network()
    distances = np.asarray(network.path_length_km, dtype=float)
    phases = np.asarray(network.phase_indices, dtype=int)
    losses = np.asarray(entry["home_loss_pct"], dtype=float)
    order = np.lexsort((np.arange(len(distances)), distances))
    rank = np.arange(1, len(order) + 1)

    fig, ax = plt.subplots(figsize=(10.2, 5.2), facecolor="white")
    equal_loss = float(entry["equal"])
    for phase_index, phase in enumerate("ABC"):
        mask = phases[order] == phase_index
        ax.scatter(
            rank[mask],
            losses[order][mask],
            s=58,
            color=PHASE_COLORS[phase],
            marker=f"${phase}$",
            linewidths=0.0,
            zorder=3,
            label=f"Phase {phase}",
        )
    ax.axhline(
        equal_loss,
        color=ORANGE,
        linestyle="--",
        linewidth=1.6,
        label=f"Equal cut: {equal_loss:.1f} % for every home",
        zorder=2,
    )
    ax.set_xlim(0.0, 56.0)
    ax.set_ylim(-0.6, 14.6)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 55])
    ax.set_xlabel(
        "Home, ordered by cable distance from the transformer (nearest first)",
        fontsize=11,
    )
    ax.set_ylabel("Energy lost (% of the home's annual solar)", fontsize=11)
    ax.set_title(
        "Own trimming at 245 V, one street: far homes on phases A and B carry the loss",
        fontsize=12.5,
        fontweight="bold",
        color=BLACK,
        pad=10,
    )
    ax.grid(axis="y", color=GRAY, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    handles = [
        Line2D(
            [0],
            [0],
            marker=f"${phase}$",
            linestyle="none",
            markersize=10,
            markerfacecolor=PHASE_COLORS[phase],
            markeredgecolor=PHASE_COLORS[phase],
            label=f"Phase {phase}",
        )
        for phase in "ABC"
    ]
    handles.append(
        Line2D([0], [0], color=ORANGE, linestyle="--", linewidth=1.6,
               label=f"Equal cut: {equal_loss:.1f} % for every home")
    )
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.2)
    fig.tight_layout()
    _save(fig, REPO_ROOT / "docs" / "img" / "year_fairness.png")


def main() -> None:
    results = _load_results()
    make_loss(results)
    make_fairness(results)
    print("Wrote docs/img/year_loss.png, docs/img/year_fairness.png")


if __name__ == "__main__":
    main()
