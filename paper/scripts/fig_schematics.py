"""Schematic panels: Fig. 1 (tower details, planning timeline) and Fig. 2 (workflow)."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon  # noqa: E402

import tower  # noqa: E402


def box(ax, x, y, w, h, text, face="1.0", fs_=8, bold=False, lw=0.7, ls="-"):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                       fc=face, ec="k", lw=lw, ls=ls)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs_, fontweight="bold" if bold else "normal",
            linespacing=1.15)
    return p


def arrow(ax, x0, y0, x1, y1, lw=0.8):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color="k", mutation_scale=11, shrinkA=0, shrinkB=0))


def fig01a():
    dets = tower.details()
    fig, ax = plt.subplots(figsize=(2.3, 3.4))
    z = np.linspace(0, tower.H_TOWER, 200)
    D, _ = tower.geometry(z)
    s = 2.2
    ax.add_patch(Polygon(np.r_[np.c_[-s * D / 2, z], np.c_[s * D[::-1] / 2, z[::-1]]], fc="0.93", ec="k", lw=0.8))
    for d in dets:
        r = s * tower.geometry(d["z"])[0] / 2
        if d["kind"] == "girth":
            ax.plot([-r, r], [d["z"], d["z"]], color="0.35", lw=0.6)
        elif d["kind"] == "flange":
            ax.plot([-r - 0.8, r + 0.8], [d["z"], d["z"]], color="k", lw=2.0)
    ax.add_patch(Rectangle((-1.6, 0.6), 3.2, 3.2, fc="0.2", ec="k", lw=0.5))
    rN = s * 3.87 / 2
    ax.add_patch(Rectangle((-rN - 1.5, tower.H_TOWER), 2 * rN + 6.5, 3.0, fc="0.6", ec="k", lw=0.5))
    ax.text(rN + 6.8, tower.H_TOWER + 1.5, "rotor-nacelle\nassembly 350 t", fontsize=7, va="center")
    for zz, lab in ((14.6, "section 1"), (43.8, "section 2"), (73.0, "section 3")):
        ax.text(-s * tower.geometry(zz)[0] / 2 - 1.0, zz, lab, fontsize=7, ha="right", va="center", rotation=90)
    xr = 9.0
    for zt, lab in ((2.2, "door opening edges (2)"), (0.3, "base flange"), (29.2, "section flanges (2)"),
                    (13.1, "girth welds (19)")):
        r = s * tower.geometry(zt)[0] / 2
        ax.annotate(lab, xy=(r + 0.2, zt), xytext=(xr, zt + (6 if zt == 2.2 else (-4 if zt == 0.3 else 0))),
                    fontsize=7, va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    ax.annotate("", xy=(xr - 0.5, 58.4), xytext=(xr - 0.5, 33), arrowprops=dict(arrowstyle="-", lw=0.0))
    ax.plot([s * tower.geometry(58.4)[0] / 2 + 0.2, xr - 0.3], [58.4, 31.0], color="0.3", lw=0.5)
    ax.set_xlim(-14, 25); ax.set_ylim(-3, 95)
    ax.set_xticks([]); ax.set_ylabel("height [m]")
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    fs.save(fig, "fig01_a")


def fig01b():
    fig = plt.figure(figsize=(3.0, 3.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    # timeline
    y0 = 0.9
    ax.plot([0.04, 0.96], [y0, y0], color="k", lw=0.9)
    for x, lab in ((0.04, "0"), (0.52, "now: 20 yr\n(case B: 25 yr)"), (0.96, "35 yr\n(B: 40 yr)")):
        ax.plot([x, x], [y0 - 0.015, y0 + 0.015], color="k", lw=0.9)
        ax.text(x, y0 + 0.03, lab, ha="center", va="bottom", fontsize=7)
    ax.text(0.28, y0 - 0.035, "design life, survived", ha="center", va="top", fontsize=7)
    ax.text(0.74, y0 - 0.035, "15-yr extension", ha="center", va="top", fontsize=7)
    for x, lab in ((0.67, "5"), (0.74, "7.5"), (0.81, "10")):
        ax.plot([x], [y0], marker="v", color="0.3", ms=4)
    ax.text(0.74, y0 + 0.03, "re-inspection", ha="center", va="bottom", fontsize=6.5, color="0.3")
    # option tree
    box(ax, 0.5, 0.71, 0.9, 0.075, "per welded detail, now (6 actions)", face="0.9", fs_=7.5)
    acts = ["none", "inspect", "HFMI", "inspect\n+ HFMI", "Fe-SMA\npatch", "inspect\n+ Fe-SMA"]
    for k, a in enumerate(acts):
        x = 0.1 + k * 0.16
        box(ax, x, 0.585, 0.145, 0.085, a, fs_=6.5)
        arrow(ax, x, 0.672, x, 0.63)
    box(ax, 0.5, 0.455, 0.9, 0.075, "mid-term re-inspection: no, or at 5, 7.5 or 10 yr", face="0.9", fs_=7.5)
    for k in range(6):
        x = 0.1 + k * 0.16
        arrow(ax, x, 0.542, x, 0.495)
    box(ax, 0.5, 0.335, 0.9, 0.075, "12 or 24 options per detail, one-hot", fs_=7.5, bold=True)
    arrow(ax, 0.5, 0.417, 0.5, 0.375)
    box(ax, 0.27, 0.19, 0.43, 0.12, "access charges\ninternal platforms,\nrope access per section", fs_=6.8)
    box(ax, 0.73, 0.19, 0.43, 0.12, "farm mobilization\ncrew, rope-access team,\nmid-term crew", fs_=6.8, ls="--")
    arrow(ax, 0.38, 0.297, 0.3, 0.252); arrow(ax, 0.62, 0.297, 0.7, 0.252)
    ax.text(0.5, 0.075, "objectives: total cost and failure risk in the extension", ha="center", fontsize=7.2)
    fs.save(fig, "fig01_b")


def fig02():
    fig = plt.figure(figsize=(fs.FULL, 3.3))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    W, H = 0.215, 0.15
    col = [0.12, 0.37, 0.63, 0.88]
    r1, r2 = 0.78, 0.38
    box(ax, col[0], r1, W, H, "tower model\nOpenSees, modal\ntransfer", face="0.92")
    box(ax, col[1], r1, W, H, "spectral fatigue\nKaimal turbulence,\nDirlik, wind rose", face="0.92")
    box(ax, col[2], r1, W, H, "fracture mechanics\nParis law, POD,\nsurvival updating", face="0.92")
    box(ax, col[3], r1, W, H, "storm fracture\nBS 7910 failure\nassessment diagram", face="0.92")
    for a, b in ((0, 1), (1, 2), (2, 3)):
        arrow(ax, col[a] + W / 2, r1, col[b] - W / 2, r1)
    box(ax, 0.5, 0.58, 0.62, 0.1, r"probability tables $p_i(a \mid U, G)$ for every detail $i$ and option $a$", fs_=8)
    ax.plot([col[3], col[3]], [r1 - H / 2, 0.58], color="k", lw=0.8)
    arrow(ax, col[3], 0.58, 0.5 + 0.31, 0.58)
    box(ax, col[0], r2, W, H, "exact system risk\nquadrature over\n$U$ and $G$")
    box(ax, col[1], r2, W, H, "quadratic risk $R_2$\n+ costs, access\ncharges = QUBO", bold=False)
    box(ax, col[2], r2, W, H, "solvers\nW- and PBI-QUBO,\nexact MILP, NSGA-II")
    box(ax, col[3], r2, W, H, "cost-risk fronts\nplans, rules,\nguidelines")
    arrow(ax, 0.3, 0.53, col[0], r2 + H / 2); arrow(ax, 0.5, 0.53, col[1], r2 + H / 2)
    arrow(ax, col[1] + W / 2, r2, col[2] - W / 2, r2); arrow(ax, col[2] + W / 2, r2, col[3] - W / 2, r2)
    yb = 0.2
    ax.plot([col[0], col[0], col[3]], [r2 - H / 2, yb, yb], color="0.4", lw=0.8, ls="--")
    arrow(ax, col[3], yb, col[3], r2 - H / 2)
    ax.text(0.5, yb + 0.02, "front plans re-evaluated with the exact risk", ha="center", fontsize=7, color="0.3")
    box(ax, 0.5, 0.07, 0.96, 0.1, "wind farm: wake damage multiplier per tower, shared $U$ and $G$,\n"
        "mobilization charges, expected number of tower failures", fs_=7.5, ls="--")
    fs.save(fig, "fig02")


if __name__ == "__main__":
    fig01a(); fig01b(); fig02()
    print("done")
