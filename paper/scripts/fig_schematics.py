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
    R = lambda zz: s * tower.geometry(zz)[0] / 2                      # noqa: E731
    ax.add_patch(Polygon(np.r_[np.c_[-s * D / 2, z], np.c_[s * D[::-1] / 2, z[::-1]]], fc="0.93", ec="k", lw=0.8))
    for d in dets:
        r = R(d["z"])
        if d["kind"] == "girth":
            ax.plot([-r, r], [d["z"], d["z"]], color="0.35", lw=0.6)
        elif d["kind"] == "flange":
            ax.plot([-r - 0.8, r + 0.8], [d["z"], d["z"]], color="k", lw=2.0, solid_capstyle="butt")
    dw, dh = 3.2, 3.2
    ax.add_patch(Rectangle((-dw / 2, 0.6), dw, dh, fc="0.25", ec="k", lw=0.5))
    rN = R(tower.H_TOWER)
    ax.add_patch(Rectangle((-rN - 1.0, tower.H_TOWER), 2 * rN + 2.0, 2.6, fc="0.6", ec="k", lw=0.5))
    for zz, lab in ((14.6, "section 1"), (43.8, "section 2"), (73.0, "section 3")):
        ax.text(-R(zz) - 2.6, zz, lab, fontsize=7, ha="center", va="center", rotation=90)
    # callouts: label in a right-hand column, leader ending in a dot on the target
    xl = 10.5

    def call(label, ylab, targets):
        for (xt, yt) in targets:
            ax.plot([xl - 0.4, xt], [ylab, yt], color="0.25", lw=0.5, zorder=5)
            ax.plot([xt], [yt], "o", ms=2.2, color="k", zorder=6)
        ax.text(xl, ylab, label, fontsize=7, va="center", ha="left")
    call("rotor-nacelle\nassembly 350 t", 86.0, [(rN + 1.0, tower.H_TOWER + 1.3)])
    call("section flanges (2)", 44.0, [(R(58.4) + 0.8, 58.4), (R(29.2) + 0.8, 29.2)])
    call("girth welds (19)", 17.5, [(R(17.5), 17.5)])
    call("door opening,\ntwo edges", 7.0, [(dw / 2, 2.2)])
    call("base flange", -1.5, [(R(0.3) + 0.8, 0.3)])
    ax.set_xlim(-14, 25); ax.set_ylim(-4, 95)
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
    ax.text(0.74, y0 - 0.075, "15-yr extension", ha="center", va="top", fontsize=7)
    for x, lab in ((0.667, "+5"), (0.74, "+7.5"), (0.813, "+10")):
        ax.plot([x], [y0 + 0.012], marker="v", color="0.3", ms=4)
        ax.text(x, y0 - 0.022, lab, ha="center", va="top", fontsize=6, color="0.3")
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
    fig = plt.figure(figsize=(fs.FULL, 3.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    W, H = 0.215, 0.17
    col = [0.12, 0.37, 0.63, 0.88]
    r1, rt, r2, rf = 0.86, 0.6, 0.36, 0.08
    box(ax, col[0], r1, W, H, "tower model\nOpenSees, modal\ntransfer", face="0.92")
    box(ax, col[1], r1, W, H, "spectral fatigue\nKaimal turbulence,\nDirlik, wind rose", face="0.92")
    box(ax, col[2], r1, W, H, "fracture mechanics\nParis law, POD,\nsurvival updating", face="0.92")
    box(ax, col[3], r1, W, H, "storm fracture\nBS 7910 failure\nassessment diagram", face="0.92")
    for a, b in ((0, 1), (1, 2), (2, 3)):
        arrow(ax, col[a] + W / 2, r1, col[b] - W / 2, r1)
    th = 0.1
    box(ax, 0.5, rt, 0.975, th, r"probability tables $p_i(o \mid U, G)$ for every detail $i$ and option $o$", fs_=8)
    arrow(ax, col[3], r1 - H / 2, col[3], rt + th / 2)
    box(ax, col[0], r2, W, H, "quadratic risk $R_2$\n+ costs, access\ncharges = QUBO")
    box(ax, col[1], r2, W, H, "solvers\nW- and PBI-QUBO,\nexact MILP, NSGA-II")
    box(ax, col[2], r2, W, H, "exact system risk\nof every front plan,\nquadrature on $U$, $G$")
    box(ax, col[3], r2, W, H, "cost-risk fronts\nplans, rules,\nguidelines", bold=False)
    arrow(ax, col[0], rt - th / 2, col[0], r2 + H / 2)
    arrow(ax, col[2], rt - th / 2, col[2], r2 + H / 2)
    for a, b in ((0, 1), (1, 2), (2, 3)):
        arrow(ax, col[a] + W / 2, r2, col[b] - W / 2, r2)
    box(ax, 0.5, rf, 0.975, 0.12, "wind farm: wake damage factor per tower, shared $U$ and $G$,\n"
        "mobilization charges, expected number of tower failures", fs_=7.5, ls="--")
    for c in (col[0], col[2]):
        ax.annotate("", xy=(c, r2 - H / 2), xytext=(c, rf + 0.06),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k", ls="--", mutation_scale=11,
                                    shrinkA=0, shrinkB=0))
    fs.save(fig, "fig02")


if __name__ == "__main__":
    fig01a(); fig01b(); fig02()
    print("done")
