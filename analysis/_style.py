"""Shared look for the analysis figures (matplotlib). Colors: the validated default palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e6e5e1", "#a9a8a3"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f1f6fd", "#257de0"])
DIV = LinearSegmentedColormap.from_list("div", ["#f47230", "#efeeea", "#257de0"])
SYNTHETIC = "Synthetic ground truth: tests the pipeline, not realism."

LABELS = {
    "rules": "Rules",
    "behavioral_mnl": "Behavioral (MNL)",
    "behavioral_gbt": "Behavioral (GBT)",
    "rl_human": "RL, human-like",
    "rl": "RL (benchmark)",
    "random": "Random",
    "llm": "LLM",
    "llm_qwen3_4b": "LLM (qwen3:4b)",
    "truth": "Truth itself",
    "subsidy": "Subsidy",
    "subsidy_landlords": "Subsidy + landlords",
    "code": "Defensible-space code",
    "insurance_discount": "Insurance discount",
    "insurance_discount_6": "Insurance discount, 6%",
    "early_warning": "Earlier warnings",
    "tourist_alerts": "Tourist alerts",
    "landlord_requirement": "Landlord requirement",
    "valley_town": "Valley town",
    "resort_corridor": "Resort corridor",
    "park_edge_campground": "Park-edge campground",
}


def name(x: str) -> str:
    return LABELS.get(x, x)


def setup() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "sans-serif",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlesize": 8.5,
            "axes.titlelocation": "left",
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "svg.hashsalt": "gye",
        }
    )


def clean(ax: Axes, grid: str | None = "x") -> None:
    for s in ax.spines.values():
        s.set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)  # type: ignore[arg-type]
    ax.set_axisbelow(True)


def finish(fig: Figure, path: Path, title: str, note: str, head: float = 0.32) -> None:
    """Title on top, caveat at the bottom, then save. ``head`` is the space for the title
    (and a legend), in inches. Same inputs give the same bytes."""
    fig.text(0.015, 1 - 0.07 / fig.get_figheight(), title, va="top", fontsize=11, color=INK)
    lines = note.count("\n") + 1
    h = fig.get_figheight()
    fig.text(0.015, 0.06 / h, note, color=MUTED, fontsize=7, va="bottom")
    fig.tight_layout(rect=(0, (0.12 + 0.13 * lines) / h, 1, 1 - head / h))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, metadata={"Software": None})
    plt.close(fig)
