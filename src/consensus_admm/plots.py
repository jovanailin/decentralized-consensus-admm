"""Shared figure style."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, GREY, ORANGE = "#3b6ea5", "#9aa5b1", "#c9733a"
INK = "#2b2b2b"

# gradient methods grey, pairwise ADMM blue, hybrid ADMM orange
STYLE = {
    "DGD": dict(color=GREY, linestyle="-", linewidth=1.6),
    "EXTRA": dict(color=GREY, linestyle="--", linewidth=1.6),
    "CADMM": dict(color=GREY, linestyle=":", linewidth=1.8),
    "DADMM": dict(color=BLUE, linestyle="-", linewidth=1.8),
    "WDADMM": dict(color=BLUE, linestyle="--", linewidth=1.8),
    "HADMM": dict(color=ORANGE, linestyle="--", linewidth=1.8),
    "WHADMM": dict(color=ORANGE, linestyle="-", linewidth=1.8),
}
LABEL = {"CADMM": "CADMM (needs a server)"}


def use_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.color": "#e6e8eb",
        "grid.linewidth": 0.8,
    })


def style(name: str) -> dict:
    return dict(STYLE.get(name, dict(color=INK)), label=LABEL.get(name, name))


def draw_graph(ax, adj, pos, node_color=BLUE, node_size=90, labels=None):
    """Nodes and edges at the given positions (array of shape n x 2, columns x and y)."""
    pos = np.asarray(pos)
    n = len(adj)
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                ax.plot(pos[[i, j], 0], pos[[i, j], 1], color=GREY, linewidth=1.2, zorder=1)
    ax.scatter(pos[:, 0], pos[:, 1], s=node_size, color=node_color, edgecolor="white", linewidth=1.0, zorder=2)
    if labels is not None:
        for (x, y), text in zip(pos, labels):
            ax.annotate(str(text), (x, y), ha="center", va="center", fontsize=7, color="white", zorder=3)


def circle_layout(n: int) -> np.ndarray:
    angle = 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(angle), np.sin(angle)])


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
