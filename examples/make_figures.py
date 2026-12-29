"""Generate the three README figures from results/study.json.

Usage::

    python examples/make_figures.py

Outputs (150 dpi, white background, colour-blind safe palette):
``docs/img/hero.png``, ``docs/img/probability.png``, ``docs/img/measures.png``.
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
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import streetsolar  # noqa: E402
from streetsolar import Case  # noqa: E402

PHASE_COLORS = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
BLACK = "#1A1A1A"
GRAY = "#D6D6D6"
BLUE = "#0072B2"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
GREEN = "#009E73"
DPI = 150


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def _load_study() -> dict:
    study_path = REPO_ROOT / "results" / "study.json"
    if not study_path.is_file():
        raise SystemExit(
            "results/study.json is missing; run examples/run_study.py first"
        )
    return json.loads(study_path.read_text(encoding="utf-8"))


def _highest_home(network, solar_homes: list[int]) -> tuple[int, float]:
    flags = streetsolar.flags_for_homes(solar_homes, network.n_homes)
    voltage = np.abs(streetsolar.exact_voltages(network, flags, Case()))
    index = int(np.argmax(voltage))
    return index, float(voltage[index])


def make_hero(study: dict) -> None:
    network = streetsolar.default_network()
    feeder = network.feeder
    coordinates = {int(k): v for k, v in feeder.bus_xy_m.items()}

    line_segments = []
    for line in feeder.lines:
        if line.from_bus in coordinates and line.to_bus in coordinates:
            x1, y1 = coordinates[line.from_bus]
            x2, y2 = coordinates[line.to_bus]
            line_segments.append(((x1, y1), (x2, y2)))

    all_xy = np.array(list(coordinates.values()), dtype=float)
    min_xy = all_xy.min(axis=0)
    max_xy = all_xy.max(axis=0)
    pad = 10.0

    base = study["base_case"]
    panels = [
        (
            "7 roofs: 253.9 V, over the limit",
            list(base["worst_seven"]["homes"]),
            False,
        ),
        (
            "51 roofs: 252.9 V, within the limit",
            list(base["enumeration_51"]["lowest_max_homes"]),
            True,
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.9), facecolor="white")
    for ax, (title, solar_homes, within) in zip(axes, panels):
        for (x1, y1), (x2, y2) in line_segments:
            ax.plot(
                [x1 - min_xy[0], x2 - min_xy[0]],
                [y1 - min_xy[1], y2 - min_xy[1]],
                color=GRAY,
                linewidth=0.75,
                solid_capstyle="round",
                zorder=1,
            )
        solar_set = set(solar_homes)
        for index, home in enumerate(feeder.homes):
            x, y = network.xy_m[index] - min_xy
            color = PHASE_COLORS[home.phase]
            if (index + 1) in solar_set:
                ax.scatter(
                    [x],
                    [y],
                    s=48,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                )
            else:
                ax.scatter(
                    [x],
                    [y],
                    s=42,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=1.25,
                    zorder=3,
                )

        highest_index, highest_v = _highest_home(network, solar_homes)
        hx, hy = network.xy_m[highest_index] - min_xy
        ax.scatter(
            [hx],
            [hy],
            s=180,
            facecolor="none",
            edgecolor=BLACK,
            linewidth=1.5,
            zorder=4,
        )
        # The upper right corner of the street has no homes: keep the label there.
        span = max_xy - min_xy
        ax.annotate(
            f"highest {highest_v:.1f} V",
            xy=(hx, hy),
            xytext=(span[0] * 0.86, span[1] * 0.9),
            textcoords="data",
            fontsize=8.5,
            color=BLACK,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#8A8A8A",
                "linewidth": 0.6,
            },
            arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.8},
            zorder=5,
        )
        ax.set_title(title, fontsize=13, fontweight="bold", color=BLACK, pad=9)
        ax.set_xlim(-pad, (max_xy[0] - min_xy[0]) + pad)
        ax.set_ylim(-pad, (max_xy[1] - min_xy[1]) + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#B8B8B8")
            spine.set_linewidth(0.8)
        ax.set_facecolor("white")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=8,
            markerfacecolor=PHASE_COLORS[phase],
            markeredgecolor="white",
            label=f"Phase {phase}",
        )
        for phase in ("A", "B", "C")
    ]
    legend_handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=8,
                markerfacecolor=PHASE_COLORS["A"],
                markeredgecolor="white",
                label="Solar home (filled)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=8,
                markerfacecolor="white",
                markeredgecolor=PHASE_COLORS["A"],
                markeredgewidth=1.4,
                label="No solar (open)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=11,
                markerfacecolor="none",
                markeredgecolor=BLACK,
                markeredgewidth=1.5,
                label="Highest voltage home",
            ),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.015),
        columnspacing=1.2,
        handletextpad=0.4,
    )
    fig.text(
        0.5,
        0.075,
        "Base case: 240.18 V busbar, 3,680 W per roof, 300 W daytime load, 253 V limit.",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#444444",
    )
    fig.subplots_adjust(left=0.025, right=0.975, top=0.93, bottom=0.16, wspace=0.06)
    _save(fig, REPO_ROOT / "docs" / "img" / "hero.png")


def make_probability(study: dict) -> None:
    probability = study["probability"]
    roofs = np.array(probability["roofs"], dtype=int)
    values = np.array(probability["violation_probability"], dtype=float)
    safe_n = study["base_case"]["safe_anywhere"]
    best_n = study["base_case"]["best_choice"]["n"]

    fig, ax = plt.subplots(figsize=(9.0, 5.0), facecolor="white")
    ax.step(
        np.append(roofs, 56),
        np.append(values, values[-1]),
        where="post",
        color=BLUE,
        linewidth=2.0,
        label="Violation probability",
        zorder=3,
    )
    ax.scatter(
        roofs[::5],
        values[::5],
        s=24,
        color=BLUE,
        zorder=4,
    )
    ax.axvline(
        safe_n,
        color=ORANGE,
        linestyle="--",
        linewidth=1.5,
        label=f"Safe anywhere: {safe_n} roofs",
        zorder=2,
    )
    ax.axvline(
        best_n,
        color=PURPLE,
        linestyle=":",
        linewidth=1.9,
        label=f"Best choice found: {best_n} roofs",
        zorder=2,
    )
    ax.set_xlim(-0.5, 55.5)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xticks(np.arange(0, 56, 5))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _pos: f"{value * 100:.0f}%")
    )
    ax.grid(axis="both", color="#E3E3E3", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Number of solar roofs", fontsize=11)
    ax.set_ylabel("Probability of exceeding 253 V", fontsize=11)
    ax.set_title(
        "Violation probability for a random choice of homes\n"
        "Base case, 2,000 random choices at each roof count",
        fontsize=12.5,
        fontweight="bold",
        color=BLACK,
        pad=10,
    )
    ax.legend(loc="center left", bbox_to_anchor=(0.14, 0.6), frameon=False, fontsize=9.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_facecolor("white")
    fig.tight_layout()
    _save(fig, REPO_ROOT / "docs" / "img" / "probability.png")


def make_measures(study: dict) -> None:
    order = [
        ("nothing", "Nothing"),
        ("busbar_2.5_percent_lower", "Busbar 2.5% lower"),
        ("pv_pf_0.95_absorbing", "PV power factor 0.95 absorbing"),
        ("three_phase_inverters", "Three-phase inverters"),
        ("phases_alternating_by_distance", "Phases alternating A, B, C"),
    ]
    blocks = study["measures"]
    labels = [label for _, label in order]
    y_positions = np.arange(len(labels), dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.9), sharey=True, facecolor="white")
    for ax, block in zip(axes, blocks):
        v0 = block["v0"]
        safe_values = []
        best_values = []
        p5_values = []
        p50_values = []
        p95_values = []
        for key, _label in order:
            payload = block["measures"][key]
            safe_values.append(payload["safe_anywhere"])
            best_values.append(payload["best_found_at_least"])
            adoption = payload["random_adoption"]
            p5_values.append(adoption["p5"])
            p50_values.append(adoption["p50"])
            p95_values.append(adoption["p95"])
        safe_values = np.array(safe_values, dtype=float)
        best_values = np.array(best_values, dtype=float)
        p5_values = np.array(p5_values, dtype=float)
        p50_values = np.array(p50_values, dtype=float)
        p95_values = np.array(p95_values, dtype=float)
        y = y_positions
        ax.barh(
            y,
            best_values,
            height=0.44,
            color=BLUE,
            alpha=0.78,
            label="Best found (at least)",
            zorder=1,
        )
        lower = np.maximum(p50_values - p5_values, 0.0)
        upper = np.maximum(p95_values - p50_values, 0.0)
        ax.errorbar(
            p50_values,
            y,
            xerr=np.vstack([lower, upper]),
            fmt="o",
            color=ORANGE,
            ecolor=BLACK,
            elinewidth=1.25,
            capsize=3.5,
            markersize=6.0,
            markerfacecolor=ORANGE,
            markeredgecolor=BLACK,
            markeredgewidth=0.6,
            label="Random adoption: p50 with p5-p95 range",
            zorder=3,
        )
        ax.scatter(
            safe_values,
            y + 0.22,
            marker="v",
            s=58,
            color=GREEN,
            edgecolor="white",
            linewidth=0.6,
            label="Safe anywhere",
            zorder=4,
        )
        ax.set_xlim(0.0, 60.0)
        ax.set_xticks(np.arange(0, 61, 10))
        ax.set_xlabel("Number of solar roofs", fontsize=11)
        ax.set_title(
            f"Busbar {v0:g} V", fontsize=12.5, fontweight="bold", color=BLACK, pad=9
        )
        ax.grid(axis="x", color="#E3E3E3", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(len(labels) - 0.55, -0.65)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.set_facecolor("white")
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(labels, fontsize=10)
    axes[1].tick_params(axis="y", left=False, labelleft=False)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9.3,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(left=0.20, right=0.98, top=0.88, bottom=0.21, wspace=0.10)
    _save(fig, REPO_ROOT / "docs" / "img" / "measures.png")


def main() -> None:
    study = _load_study()
    make_hero(study)
    make_probability(study)
    make_measures(study)
    print("Wrote docs/img/hero.png, docs/img/probability.png, docs/img/measures.png")


if __name__ == "__main__":
    main()
