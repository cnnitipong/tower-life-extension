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
    ax.scatter(pp[:, 1], pp[:, 0], s=1.6, c="k", marker="s", lw=0)
    nx = I.n_x
    ax.axhline(nx - 0.5, color="0.4", lw=0.5); ax.axvline(nx - 0.5, color="0.4", lw=0.5)
    k = I.nd and nx // I.nd                           # options per detail
    i0 = 18 * k                                       # one diagonal block (detail 19)
    ax.annotate("same detail:\none-hot, no coupling", xy=(i0 + 0.3 * k, i0 + k), xytext=(nx * 0.52, nx * 0.89),
                fontsize=7, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, mutation_scale=8, color="k", shrinkA=1, shrinkB=0),
                bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5))
    ax.set_xticks([0, 144, nx]); ax.set_yticks([0, 144, nx])
    ax.set_xlabel("variable index"); ax.set_ylabel("variable index")
    ax.text(nx * 0.25, nx * 0.75, "detail pairs:\nrisk coupling", fontsize=7, ha="center", va="center",
            bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5))
    ax.annotate("access\nvariables", xy=(nx + 1, nx * 0.18), xytext=(nx * 0.62, nx * 0.14), fontsize=7, va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, mutation_scale=8, color="k", shrinkA=1, shrinkB=0),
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
            h = 6.0
            col = cmap(norm(np.clip(p[t], b[0], b[-1] * 0.999)))
            ax.add_patch(Polygon([[x0 - 0.65, y0], [x0 + 0.65, y0], [x0 + 0.38, y0 + h], [x0 - 0.38, y0 + h]],
                                 closed=True, fc=col, ec="k", lw=0.35, zorder=3))
            ax.add_patch(plt.Circle((x0, y0), 0.95, fc="0.85" if not low[t] else "0.3", ec="k", lw=0.3, zorder=2))
        ax.set_aspect("equal"); ax.axis("off")
        xs = pos[:, 0] + 0.35 * pos[:, 1]; ys = 0.45 * pos[:, 1]
        ax.set_xlim(xs.min() - 2, xs.max() + 2); ax.set_ylim(ys.min() - 2, ys.max() + 9)
        cax = fig.add_axes([0.1, 0.13, 0.8, 0.035])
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
            ax.plot([len(z) + 0.2], [k], marker="D", ms=2.6, color="k", clip_on=False)
    ax.set_xlim(-0.5, len(z) - 0.5); ax.set_ylim(len(o) - 0.5, -0.5)
    used = sorted(set(M.ravel().tolist()))
    hs = [Patch(facecolor=ACT_COL[k], edgecolor="k", lw=0.3, label=ACT_NAME[k]) for k in used]
    hs.append(plt.Line2D([], [], marker="o", ls="", color="k", ms=2.5, label="re-inspected"))
    hs.append(plt.Line2D([], [], marker="D", ls="", color="k", ms=2.6, label=r"$K_{mat}$ = 50 tower"))
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.06, 1.0), fontsize=7, frameon=False)
    fs.save(fig, "farm_plan_matrix")


# ------------------------------------------------------------------ concept overview
def concept():
    """Fig. 1: the study in four panels, all from model data (greyscale)."""
    import pickle
    import tower as tw
    FD = np.load(os.path.join(PAPER, "data", "fig_data.npz"), allow_pickle=True)
    D = pickle.load(open(os.path.join(PAPER, "data", "farm_fig.pkl"), "rb"))["F30"]
    fig = plt.figure(figsize=(fs.FULL, 2.9))
    TOP, BOT = 0.85, 0.17

    def label(x, txt, sub):
        fig.text(x, 0.975, txt, fontsize=8.5, weight="bold", va="top")
        fig.text(x + 0.034, 0.975, sub, fontsize=8.5, va="top")

    # (a) farm layout
    ax = fig.add_axes([0.005, BOT + 0.07, 0.215, TOP - BOT - 0.07])
    pos, m, low = D["pos"], D["mult"], D["low"]
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=m, cmap="Greys", vmin=0.6, vmax=1.0, s=26, edgecolors="k",
                    linewidths=0.5, zorder=3)
    ax.scatter(pos[low, 0], pos[low, 1], s=70, facecolors="none", edgecolors="k", linewidths=0.6,
               linestyle=(0, (2, 1.5)), zorder=3)
    lo, hi = pos.min(0), pos.max(0); pad = 0.14 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - 2.2 * pad[1], hi[1] + pad[1])
    th = np.deg2rad(210.0); L = 0.22 * (hi[1] - lo[1])
    tip = np.array([lo[0] + 0.05 * (hi[0] - lo[0]), lo[1] - 1.75 * pad[1]]) + L * np.array([-np.sin(th), -np.cos(th)])
    tail = tip - L * np.array([-np.sin(th), -np.cos(th)])
    ax.annotate("", xy=tip, xytext=tail, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k", mutation_scale=9,
                                                         shrinkA=0, shrinkB=0))
    ax.text(tip[0] + 0.04 * (hi[0] - lo[0]), tail[1], "wind from 210\u00b0", fontsize=7, va="bottom")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    cax = fig.add_axes([0.03, BOT - 0.02, 0.165, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=7, length=2, pad=1); cb.outline.set_linewidth(0.4)
    cb.set_label("wake damage factor", fontsize=7, labelpad=1)
    ax.text(0.5, -0.02, "dashed ring: low-toughness steel", transform=ax.transAxes, ha="center", va="top", fontsize=6.6)
    label(0.005, "(a)", "30 aging towers")

    # (b) one tower: geometry to scale (diameter x 2.5) and detail risk
    at = fig.add_axes([0.29, BOT, 0.07, TOP - BOT])
    zz = np.linspace(0, tw.H_TOWER, 50); dd = np.array([tw.geometry(z)[0] for z in zz]) * 2.5 / 2
    at.fill_betweenx(zz, -dd, dd, color="0.93", lw=0)
    at.plot(-dd, zz, color="k", lw=0.6); at.plot(dd, zz, color="k", lw=0.6)
    at.add_patch(Rectangle((-2.2, 1.0), 4.4, 2.6, fc="0.45", ec="k", lw=0.4, zorder=3))
    z, kind, p0 = FD["A24u:z"], FD["A24u:kind"], FD["A24u:p0"]
    for zi, ki in zip(z, kind):
        if ki == "door":
            continue
        w = np.interp(zi, zz, dd)
        at.plot([-w, w], [zi, zi], color="k", lw=1.1 if ki == "flange" else 0.5, solid_capstyle="butt", zorder=4)
    at.set_xlim(-9, 9); at.set_ylim(-1, 90)
    at.set_xticks([]); at.set_ylabel("height [m]", labelpad=1)
    for s_ in ("top", "right", "bottom"):
        at.spines[s_].set_visible(False)
    ab = fig.add_axes([0.365, BOT, 0.125, TOP - BOT], sharey=at)
    shade = {"door": "0.0", "flange": "0.45", "girth": "0.8"}
    off = {}
    for zi, ki, pi in zip(z, kind, p0):
        dz = 0.0
        if ki == "door":                       # two door edges at one height: draw one above the other
            off[zi] = off.get(zi, -1) + 1; dz = -0.6 + 1.4 * off[zi]
        ab.barh(zi + dz, max(pi, 1e-6), height=1.2, left=1e-6, color=shade[ki], edgecolor="k", linewidth=0.3)
    ab.text(1.2e-5, 64, "$P_f < 10^{-5}$ above 60 m", fontsize=6.3, va="center", color="0.25")
    ab.set_xscale("log"); ab.set_xlim(1e-5, 0.2); ab.set_xticks([1e-4, 1e-2])
    ab.set_xticklabels(["$10^{-4}$", "$10^{-2}$"])
    ab.set_xlabel("$P_f$ of detail, no action", labelpad=1)
    ab.tick_params(axis="y", labelleft=False, length=0)
    for s_ in ("top", "right", "left"):
        ab.spines[s_].set_visible(False)
    ab.legend(handles=[Patch(fc=shade[k], ec="k", lw=0.3, label=n) for k, n in
                       (("door", "door edge"), ("flange", "flange"), ("girth", "girth weld"))],
              loc="upper right", fontsize=6.6, handlelength=1.0, handleheight=0.8, borderaxespad=0.1)
    label(0.262, "(b)", "24 welded details")

    # (c) options per detail
    ac = fig.add_axes([0.53, BOT, 0.22, TOP - BOT]); ac.set_axis_off()
    ac.set_xlim(0, 1); ac.set_ylim(0, 1)
    rows = ["none", "inspect", "HFMI", "inspect + HFMI", "Fe-SMA patch", "inspect + Fe-SMA"]
    x0, cw, rh, ytop = 0.67, 0.16, 0.11, 0.84
    ac.text(x0 + cw / 2, ytop + 0.02, "no", ha="center", va="bottom", fontsize=7)
    ac.text(x0 + 1.5 * cw, ytop + 0.02, "yes", ha="center", va="bottom", fontsize=7)
    ac.text(x0 + cw, ytop + 0.09, "re-inspection", ha="center", va="bottom", fontsize=7, style="italic")
    ac.text(0.0, ytop + 0.02, "action now", ha="left", va="bottom", fontsize=7, style="italic")
    ac.text(x0 + cw, ytop - 6 * rh - 0.02, "option index $o$", ha="center", va="top", fontsize=6.6)
    for r, name in enumerate(rows):
        y = ytop - (r + 1) * rh
        ac.text(0.0, y + rh / 2, name, ha="left", va="center", fontsize=6.8)
        for c in range(2):
            o = r + 6 * c + 1
            ac.add_patch(Rectangle((x0 + c * cw, y), cw, rh, fc="1.0" if (r + c) % 2 else "0.92", ec="k", lw=0.4))
            ac.text(x0 + (c + 0.5) * cw, y + rh / 2, str(o), ha="center", va="center", fontsize=7)
    ac.text(0.45, 0.05, "$x_{io} \\in \\{0, 1\\}$,  $\\sum_o x_{io} = 1$", ha="center", va="center", fontsize=7.5)
    label(0.53, "(c)", "options per detail")

    # (d) cost-risk fronts of case A
    ad = fig.add_axes([0.865, BOT, 0.13, TOP - BOT])
    FB, FN = FD["A24u:FB"], FD["A24u:FN"]
    G = FD["A24u:fam:Fe-SMA top-k, inspect rest +re-insp"]; G = G[np.argsort(G[:, 0])]
    ad.step(FN[:, 0], FN[:, 1], where="post", color="0.55", lw=0.9, ls="--", label="no re-insp.")
    ad.plot(G[:, 0], G[:, 1], color="0.3", lw=0.9, ls=":", label="best rule")
    ad.step(FB[:, 0], FB[:, 1], where="post", color="k", lw=1.2, label="optimized")
    ad.axhline(0.01, color="0.7", lw=0.5, zorder=0)
    ad.set_yscale("log"); ad.set_xlim(0, 200); ad.set_ylim(1.5e-3, 2.0)
    ad.set_xticks([0, 100, 200]); ad.set_yticks([1e-2, 1e-1, 1.0]); ad.set_yticklabels(["1 %", "10 %", "100 %"])
    ad.set_xlabel("cost [kEUR]", labelpad=1); ad.set_ylabel("$P_{sys}$, 15 yr", labelpad=1)
    ad.legend(loc="upper right", fontsize=6.6, handlelength=1.6, borderaxespad=0.0)
    fs.clean(ad)
    label(0.807, "(d)", "cost vs. risk")

    # flow arrows between panels (figure coordinates, same baseline)
    for x0_, x1_ in ((0.212, 0.247), (0.475, 0.515), (0.762, 0.797)):
        fig.add_artist(plt.matplotlib.patches.FancyArrowPatch((x0_, 0.955), (x1_, 0.955), transform=fig.transFigure,
                                                              arrowstyle="-|>", mutation_scale=9, lw=0.8, color="k"))
    fs.save(fig, "concept")


if __name__ == "__main__":
    for k in (sys.argv[1:] or ["qubo", "farm", "concept"]):
        {"qubo": qubo, "farm": farm, "concept": concept}[k]()
        print("done", k, flush=True)
