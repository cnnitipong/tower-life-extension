"""Shared greyscale figure style for the wind tower life-extension paper.

Panels are drawn at their final printed size for elsarticle review mode
(text width 390 pt = 5.40 in): FULL = 5.40 in, HALF = 2.62 in (two panels with
\\hfill in 0.49\\textwidth boxes), THIRD = 1.72 in.  Fonts are 8-9 pt so that
nothing is smaller than 8 pt in print.  Series are separated by line style,
marker and hatch; only black and greys are used.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FULL = 5.40
HALF = 2.62
THIRD = 1.72
PANELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "manuscript", "figures", "panels")
os.makedirs(PANELS, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "legend.handlelength": 2.2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.1,
    "lines.markersize": 4,
    "axes.grid": False,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.prop_cycle": matplotlib.cycler(color=["k"]),
})

# method styles: (label, color, linestyle, marker, hatch, face)
METHOD_STYLE = {
    "W":      ("W-QUBO",            "0.00", "-",  "o", "",     "0.15"),
    "PBI":    ("PBI-QUBO",          "0.35", "--", "s", "///",  "0.45"),
    "HYB":    ("W/PBI hybrid",      "0.10", (0, (5, 1, 1, 1)), "P", "++", "0.30"),
    "NSGA":   ("NSGA-II",           "0.55", "-.", "D", "xxx", "0.70"),
    "NSGA10": ("NSGA-II, 10x time", "0.40", (0, (1, 1)), "^", "...", "0.85"),
    "MILP":   ("exact (MILP)",      "0.00", "-",  ".", "",     "1.00"),
}

def style(m):
    lab, col, ls, mk, hatch, face = METHOD_STYLE[m]
    return dict(label=lab, color=col, ls=ls, marker=mk, hatch=hatch, face=face)


def save(fig, name, extra=None):
    path = os.path.join(PANELS, name + ".pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, bbox_extra_artists=extra if extra else None)
    plt.close(fig)
    return path


def clean(ax, grid_y=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, lw=0.3, color="0.85")
        ax.set_axisbelow(True)
    return ax


# one coding of the six actions for every figure (colour figures use ACT_COL, greyscale charts ACT_GREY)
ACT_NAME = {0: "none", 1: "inspect", 2: "HFMI", 3: "inspect + HFMI", 4: "Fe-SMA", 5: "inspect + Fe-SMA"}
ACT_COL = {0: "#d9d9d9", 1: "#3a7bd5", 2: "#2ca25f", 3: "#99d8c9", 4: "#e34a33", 5: "#b30000"}
ACT_GREY = {0: "1.0", 1: "0.85", 2: "0.65", 3: "0.45", 4: "0.25", 5: "0.05"}
