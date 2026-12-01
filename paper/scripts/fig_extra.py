"""Extra explanatory panels: QUBO structure, farm risk maps, farm plan matrix, overview concept.

  python fig_extra.py [qubo farm concept]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))
sys.path.insert(0, ROOT)

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mc  # noqa: E402
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch, Polygon  # noqa: E402

ACT_COL, ACT_NAME = fs.ACT_COL, fs.ACT_NAME


# ------------------------------------------------------------------ QUBO structure
def qubo():
    from problem import Instance
    I = Instance("A24u")
    Jr = np.abs(I.m_risk.J)
    Jp = np.abs(I.pen_access.J)
    n = I.n
    fig, ax = plt.subplots(figsize=(fs.HALF, fs.HALF))
    img = np.full((n, n), np.nan)
    nz = Jr > 0
    img[nz] = np.log10(Jr[nz])
    im = ax.imshow(img, cmap="Greys", vmin=-9, vmax=-2, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-9, -6, -3])
    cb.ax.set_yticklabels([r"$10^{-9}$", r"$10^{-6}$", r"$10^{-3}$"]); cb.ax.tick_params(labelsize=7)
    cb.set_label("|coupling|", fontsize=7.5)
    pp = np.argwhere(Jp > 0)
    ax.scatter(pp[:, 1], pp[:, 0], s=0.6, c="k", marker="s", lw=0)
    nx = I.n_x
    ax.axhline(nx - 0.5, color="k", lw=0.5, ls=":"); ax.axvline(nx - 0.5, color="k", lw=0.5, ls=":")
    ax.set_xticks([0, 144, nx]); ax.set_yticks([0, 144, nx])
    ax.set_xlabel("variable index"); ax.set_ylabel("variable index")
    ax.text(nx * 0.25, nx * 0.75, "detail pairs:\nrisk coupling", fontsize=7, ha="center", va="center",
            bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5))
    ax.annotate("access\nvariables", xy=(nx + 4, nx * 0.3), xytext=(nx * 0.62, nx * 0.18), fontsize=7,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, mutation_scale=8, color="k"),
                bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5))
    fs.save(fig, "qubo_a_tower")

    from farm_opt import Farm
    F = Farm("F12")
    J = (abs(F.m_risk.J) + abs(F.pen.J)).tocoo()
    fig, ax = plt.subplots(figsize=(fs.HALF, fs.HALF))
    ax.scatter(J.col, J.row, s=0.05, c="k", marker="s", lw=0, rasterized=True)
    ax.set_xlim(-20, F.n + 20); ax.set_ylim(F.n + 20, -20)
    for t in range(F.T + 1):
        ax.axhline(t * F.nb - 0.5, color="0.75", lw=0.3); ax.axvline(t * F.nb - 0.5, color="0.75", lw=0.3)
    ax.set_xlabel("variable index"); ax.set_ylabel("variable index")
    ax.set_aspect("equal")
    ax.text(0.97, 0.97, f"{F.T} towers\n{F.n} variables\n+ dense low-rank\nPBI term", transform=ax.transAxes,
            fontsize=7, ha="right", va="top", bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5))
    fs.save(fig, "qubo_b_farm")


# ------------------------------------------------------------------ farm maps
def farm():
    D = json.load(open(os.path.join(PAPER, "data", "farm_plans.json")))["F30"]
    pos = np.array(D["pos"]); low = np.array(D["low"]); m = np.array(D["mult"])
    b = np.geomspace(4e-3, 2e-2, 11)
    cmap = plt.get_cmap("jet", 10); norm = mc.BoundaryNorm(b, 10)
    for key, name in (("opt03", "farm_map_opt"), ("uni03", "farm_map_uni")):
        p = np.array(D["plans"][key]["P"])
        fig = plt.figure(figsize=(fs.HALF, 2.55))
        ax = fig.add_axes([0.02, 0.2, 0.96, 0.78])
        # oblique projection: tower drawn as tapered column, height scaled
        order = np.argsort(-(pos[:, 1] - 0.3 * pos[:, 0]))
        for t in order:
            x0, y0 = pos[t, 0] + 0.35 * pos[t, 1], 0.45 * pos[t, 1]
            h = 7.0
            col = cmap(norm(np.clip(p[t], b[0], b[-1] * 0.999)))
            ax.add_patch(Polygon([[x0 - 0.9, y0], [x0 + 0.9, y0], [x0 + 0.55, y0 + h], [x0 - 0.55, y0 + h]],
                                 closed=True, fc=col, ec="k", lw=0.35, zorder=3))
            ax.add_patch(plt.Circle((x0, y0), 1.15, fc="0.85" if not low[t] else "0.35", ec="k", lw=0.3, zorder=2))
        ax.set_aspect("equal"); ax.axis("off")
        xs = pos[:, 0] + 0.35 * pos[:, 1]; ys = 0.45 * pos[:, 1]
        ax.set_xlim(xs.min() - 3, xs.max() + 3); ax.set_ylim(ys.min() - 3, ys.max() + 10)
        cax = fig.add_axes([0.1, 0.1, 0.8, 0.035])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                          ticks=[b[0], b[5], b[-1]])
        cb.ax.set_xticklabels([f"{100 * b[0]:.1f}", f"{100 * b[5]:.1f}", f"{100 * b[-1]:.1f}"])
        cb.ax.tick_params(labelsize=7, length=1.5); cb.outline.set_linewidth(0.4)
        cb.set_label(r"tower $P_f$ in 15-yr extension [%], log scale", fontsize=7.5, labelpad=1)
        ax.text(0.0, 1.0, f"{D['plans'][key]['cost']:.0f} kEUR, E[N] = {D['plans'][key]['EN']:.2f}",
                transform=ax.transAxes, fontsize=7.5, va="top")
        fs.save(fig, name)

    # plan matrix: towers sorted by wake multiplier, details by height
    A = np.array(D["plans"]["opt03"]["A"])
    z = np.array(D["z"])
    o = np.lexsort((low, m))[::-1]
    dz = np.argsort(z)
    M = (A[o][:, dz] % 6)
    R = (A[o][:, dz] >= 6)
    cmap = mc.ListedColormap([ACT_COL[k] for k in range(6)])
    fig, ax = plt.subplots(figsize=(fs.FULL * 0.62, 2.6))
    ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=5.5, aspect="auto", interpolation="nearest")
    rr = np.argwhere(R)
    ax.scatter(rr[:, 1], rr[:, 0], s=3, c="k", marker="o", lw=0)
    names = np.array(D.get("names", [""] * len(z)))
    zs = z[dz]
    tk = [0, 1, int(np.argmin(np.abs(zs - 29.2))), int(np.argmin(np.abs(zs - 58.4))), len(z) - 1]
    tl = ["base\nflange", "doors", "flange\n29 m", "flange\n58 m", "top\n%.0f m" % zs[-1]]
    ax.set_xticks([1.5 if k == 1 else k for k in tk]); ax.set_xticklabels(tl, fontsize=6.5)
    ax.get_xticklabels()[0].set_ha("right"); ax.get_xticklabels()[1].set_ha("left")
    ax.set_xlabel("welded detail, bottom to top")
    ax.set_yticks([0, len(o) - 1]); ax.set_yticklabels([r"$\times$%.2f" % m[o][0], r"$\times$%.2f" % m[o][-1]],
                                                       fontsize=6.5)
    ax.set_ylabel("tower, by wake load multiplier", labelpad=1)
    for k, t in enumerate(o):
        if low[t]:
            ax.plot([len(z) - 0.2], [k], marker="D", ms=2.6, color="k", clip_on=False)
    used = sorted(set(M.ravel().tolist()))
    hs = [Patch(facecolor=ACT_COL[k], edgecolor="k", lw=0.3, label=ACT_NAME[k]) for k in used]
    hs.append(plt.Line2D([], [], marker="o", ls="", color="k", ms=2.5, label="re-inspected"))
    hs.append(plt.Line2D([], [], marker="D", ls="", color="k", ms=2.6, label=r"$K_{mat}$ = 50 tower"))
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.06, 1.0), fontsize=7, frameon=False)
    fs.save(fig, "farm_plan_matrix")


# ------------------------------------------------------------------ concept overview
def concept():
    fig = plt.figure(figsize=(fs.FULL, 2.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 4)

    def tower_icon(x, y, h, col, w=0.22):
        ax.add_patch(Polygon([[x - w, y], [x + w, y], [x + 0.6 * w, y + h], [x - 0.6 * w, y + h]], fc=col, ec="k",
                             lw=0.5, zorder=3))
        ax.add_patch(Rectangle((x - 0.18, y + h), 0.36, 0.12, fc="0.4", ec="k", lw=0.4, zorder=3))

    # panel 1: aging farm
    ax.text(1.3, 3.75, "aging wind farm", ha="center", fontsize=8.5, weight="bold")
    cols = ["#fdae61", "#d7191c", "#fee08b", "#d7191c", "#fdae61", "#fee08b", "#fdae61", "#d7191c", "#fee08b"]
    k = 0
    for r in range(3):
        for c in range(3):
            tower_icon(0.45 + 0.75 * c + 0.18 * r, 0.6 + 0.85 * r, 0.75, cols[k]); k += 1
    ax.annotate("", xy=(2.45, 3.05), xytext=(2.45, 2.45), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.3",
                                                                       mutation_scale=8))
    ax.text(2.5, 2.7, "wind", fontsize=7, color="0.3", rotation=90, va="center")
    # arrow
    ax.annotate("", xy=(2.95, 2.0), xytext=(2.6, 2.0), arrowprops=dict(arrowstyle="-|>", lw=0.9, mutation_scale=12))
    # panel 2: one tower, 24 details
    ax.text(3.75, 3.75, "24 welded details", ha="center", fontsize=8.5, weight="bold")
    tower_icon(3.75, 0.4, 3.0, "0.92", w=0.38)
    for zz, c in ((0.55, "#d7191c"), (0.75, "#d7191c"), (1.1, "#fdae61"), (1.5, "#fee08b"), (2.0, "#a6d96a"), (2.6, "#1a9641")):
        ax.plot([3.75 - 0.36 + 0.14 * (zz - 0.4) / 3, 3.75 + 0.36 - 0.14 * (zz - 0.4) / 3], [zz, zz], color=c, lw=2.2,
                zorder=4)
    ax.text(4.25, 0.55, "door, base flange", fontsize=7, va="center")
    ax.text(4.25, 2.6, "upper girth welds", fontsize=7, va="center")
    ax.annotate("", xy=(5.55, 2.0), xytext=(5.2, 2.0), arrowprops=dict(arrowstyle="-|>", lw=0.9, mutation_scale=12))
    # panel 3: options as one-hot
    ax.text(6.55, 3.75, "one option per detail", ha="center", fontsize=8.5, weight="bold")
    opts = ["none", "inspect", "HFMI", "Fe-SMA patch", "+ re-inspect"]
    for i, o in enumerate(opts):
        ax.add_patch(FancyBboxPatch((5.75, 3.0 - 0.52 * i), 1.6, 0.38, boxstyle="round,pad=0.02",
                                    fc=["#d9d9d9", "#3a7bd5", "#2ca25f", "#e34a33", "white"][i], ec="k", lw=0.4,
                                    alpha=0.85))
        ax.text(6.55, 3.19 - 0.52 * i, o, ha="center", va="center", fontsize=7.2,
                color="white" if i in (1, 3) else "k")
    ax.text(6.55, 0.25, "binary QUBO, solved by annealing", ha="center", fontsize=7.2)
    ax.annotate("", xy=(7.75, 2.0), xytext=(7.45, 2.0), arrowprops=dict(arrowstyle="-|>", lw=0.9, mutation_scale=12))
    # panel 4: cost-risk front
    ax.text(8.85, 3.75, "cost against risk", ha="center", fontsize=8.5, weight="bold")
    a2 = fig.add_axes([0.80, 0.18, 0.18, 0.62])
    c = np.linspace(0.02, 1, 50)
    a2.plot(c, 0.02 + 0.6 * np.exp(-4.5 * c), color="k", lw=1.3, label="optimized")
    a2.plot(c, 0.02 + 0.6 * np.exp(-2.6 * c), color="0.55", lw=1.0, ls="--", label="rule")
    a2.set_xticks([]); a2.set_yticks([]); a2.set_xlabel("cost", fontsize=7.5, labelpad=1)
    a2.set_ylabel("failure risk", fontsize=7.5, labelpad=1)
    a2.legend(fontsize=6.8, frameon=False, loc="upper right")
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    fs.save(fig, "concept")


if __name__ == "__main__":
    for k in (sys.argv[1:] or ["qubo", "farm", "concept"]):
        {"qubo": qubo, "farm": farm, "concept": concept}[k]()
        print("done", k, flush=True)
