"""Result figure panels for the manuscript (one PDF per panel, final printed size).

  python fig_results.py [fig03 fig04 ...]      (default: all)

Inputs: data/numbers.json and data/fig_data.npz (paper_numbers.py), the study files in
results/ideaA, and cached farm data (data/farm_fig.pkl, built on first use).
"""
from __future__ import annotations

import json
import os
import pickle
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from problem import OUT, Instance  # noqa: E402
from studies import cost_at  # noqa: E402
from mooce.pareto import nd_mask  # noqa: E402

DATA = os.path.join(PAPER, "data")
N = json.load(open(os.path.join(DATA, "numbers.json")))
FD = np.load(os.path.join(DATA, "fig_data.npz"), allow_pickle=True)
INSTS = ["A24u", "W24u", "B24u", "A24L"]
ILAB = {"A24u": "case A", "W24u": "case W", "B24u": "case B", "A24L": "case L"}
IMK = {"A24u": "o", "W24u": "s", "B24u": "^", "A24L": "D"}
IGR = {"A24u": "0.0", "W24u": "0.35", "B24u": "0.55", "A24L": "0.2"}
ACT = [fs.ACT_NAME[k] for k in range(6)]
ACT_GREY = [fs.ACT_GREY[k] for k in range(6)]


# ------------------------------------------------------------------ Fig. 3 (colour)
def _tower_surface(ax, zvals, vals, norm, cmap, door=True, rscale=4.0):
    import tower
    th = np.linspace(0, 2 * np.pi, 72)
    z = np.linspace(0, tower.H_TOWER, 220)
    D, _ = tower.geometry(z)
    R = rscale * D / 2
    Z, TH = np.meshgrid(z, th, indexing="ij")
    X = R[:, None] * np.cos(TH); Y = R[:, None] * np.sin(TH)
    v = np.interp(z, zvals, vals)
    C = cmap(norm(v))[:, None, :].repeat(len(th), 1)
    if door:
        dm = (Z > 0.6) & (Z < 3.8) & (np.abs(((TH - np.deg2rad(200) + np.pi) % (2 * np.pi)) - np.pi) < 0.33)
        C[dm] = (0.15, 0.15, 0.15, 1.0)
    ax.plot_surface(X, Y, Z, facecolors=C, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    lim = tower.H_TOWER / 2
    ax.set_xlim(-lim / 2.2, lim / 2.2); ax.set_ylim(-lim / 2.2, lim / 2.2); ax.set_zlim(0, tower.H_TOWER)
    ax.set_box_aspect((1, 1, 3.2), zoom=1.12)
    ax.view_init(elev=10, azim=-70)
    ax.set_axis_off()
    for zz in (0, 29.2, 58.4, 87.6):
        ax.text(lim / 2.0, -lim / 2.4, zz, f"{zz:g} m", fontsize=7, ha="left")


def _tower_image(ax, zgrid, vals, norm, cmap, weld_z, rscale=3.0):
    """Shaded cylinder rendered as an image: colour = value at that height, brightness = Lambert
    shading across the diameter; thin lines mark the welds and the door opening (radius x rscale)."""
    import tower
    zz = np.linspace(0, tower.H_TOWER, 700)
    xx = np.linspace(-1, 1, 260) * 3.0 * rscale
    D, _ = tower.geometry(zz)
    R = rscale * D / 2
    v = np.interp(zz, zgrid, vals)
    rgb = cmap(norm(v))[:, :3]
    u = xx[None, :] / R[:, None]
    inside = np.abs(u) <= 1
    light = 0.45 + 0.55 * np.sqrt(np.clip(1 - (u - 0.35) ** 2 / 1.8, 0, 1))
    img = np.ones((len(zz), len(xx), 4))
    img[..., :3] = rgb[:, None, :] * light[..., None]
    img[..., 3] = inside
    door = (zz[:, None] > 0.6) & (zz[:, None] < 3.8) & (np.abs(xx[None, :]) < 0.9 * rscale) & inside
    img[door, :3] = 0.12
    ax.imshow(img, origin="lower", extent=[xx[0], xx[-1], 0, tower.H_TOWER], aspect="auto", interpolation="bilinear")
    for w in weld_z:
        r = rscale * tower.geometry(w)[0] / 2
        ax.plot([-r, r], [w, w], color="k", lw=0.25, alpha=0.5)
    ax.plot(rscale * tower.geometry(zz)[0] / 2, zz, color="k", lw=0.5)
    ax.plot(-rscale * tower.geometry(zz)[0] / 2, zz, color="k", lw=0.5)
    ax.set_xlim(xx[0], xx[-1]); ax.set_ylim(-1, tower.H_TOWER + 1)
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)


def fig03():
    """Colour tower maps: fatigue utilization, no-action detail risk, residual risk after the 1 % plan."""
    import matplotlib.colors as mc
    I = Instance("A24u")
    z = np.array([d["z"] for d in I.dets])
    S = pickle.load(open(os.path.join(OUT, "tables_A_20.pkl"), "rb"))
    D20 = S["dvec"] * 20
    p0 = I.s1[:, 0]
    a1 = np.array(N["single"]["A24u"]["plan1"]["A"])
    p1 = I.s1[np.arange(I.nd), a1]

    def per_height(v):                     # one value per height: the largest detail value
        zu = np.unique(z)
        return zu, np.array([v[z == q].max() for q in zu])

    cmap = plt.get_cmap("jet")
    specs = [("fig03_a", D20, mc.Normalize(0, 0.7), r"fatigue utilization $D_{20}$", False),
             ("fig03_b", p0, mc.LogNorm(1e-6, 1e-1), r"detail $P_f$, no action", True),
             ("fig03_c", p1, mc.LogNorm(1e-6, 1e-1), r"detail $P_f$, plan at $P_{sys}$ = 1 %", True)]
    for name, v, norm, lab, logv in specs:
        fig = plt.figure(figsize=(1.72, 3.3))
        ax = fig.add_axes([0.30, 0.22, 0.62, 0.74])
        zu, vu = per_height(v)
        zg = np.linspace(0, 87.6, 600)
        if logv:
            vv = np.exp(np.interp(zg, zu, np.log(np.maximum(vu, 1e-9))))
        else:
            vv = np.interp(zg, zu, vu)
        _tower_image(ax, zg, vv, norm, cmap, zu)
        ax.set_ylabel("height [m]")
        ax.set_yticks([0, 20, 40, 60, 80])
        cax = fig.add_axes([0.14, 0.09, 0.78, 0.03])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7)
        cb.set_label(lab, fontsize=8)
        fs.save(fig, name)


# ------------------------------------------------------------------ Fig. 4 verification
def fig04():
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.5))
    for inst in INSTS:
        d = json.load(open(os.path.join(OUT, "studies", f"{inst}_mc.json")))
        e = np.array([r["exact"] for r in d["rows"]]); m = np.array([r["mc"] for r in d["rows"]])
        se = np.array([r["se"] for r in d["rows"]])
        ax.errorbar(e, m, yerr=2 * se, fmt=IMK[inst], ms=3.5, mfc="white", mec=IGR[inst], ecolor=IGR[inst],
                    elinewidth=0.6, capsize=1.5, label=ILAB[inst])
    lim = [2e-4, 0.6]
    ax.plot(lim, lim, color="0.5", lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"$P_{sys}$, quadrature"); ax.set_ylabel(r"$P_{sys}$, Monte Carlo ($\pm$2 s.e.)")
    ax.legend(loc="upper left", fontsize=7)
    fs.clean(ax); fs.save(fig, "fig04_a")

    fig, ax = plt.subplots(figsize=(fs.HALF, 2.5))
    for inst in INSTS:
        I = Instance(inst)
        A = FD[f"{inst}:AB"]; Fx = FD[f"{inst}:FB"]
        r2 = I.F(A, "bi", "R2")[:, 1]
        ax.plot(Fx[:, 1], 100 * (r2 - Fx[:, 1]) / Fx[:, 1], IMK[inst], ms=2.2, mfc="white", mec=IGR[inst], mew=0.5,
                label=ILAB[inst], lw=0)
        if inst == "A24u":
            r1 = I.F(A, "bi", "R1")[:, 1]
            ax.plot(Fx[:, 1], 100 * (r1 - Fx[:, 1]) / Fx[:, 1], "x", ms=2.2, mew=0.5, color="0.0", lw=0,
                    label="case A, first order")
    ax.axhline(0, color="0.5", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_xlabel(r"exact $P_{sys}$ of front plan")
    ax.set_ylabel("error of risk surrogate [%]")
    ax.set_ylim(-30, 45)
    ax.legend(loc="upper left", fontsize=6.3, ncol=1)
    fs.clean(ax); fs.save(fig, "fig04_b")


# ------------------------------------------------------------------ Fig. 5 A24 fronts, plan, re-inspection
def fig05():
    inst = "A24u"
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.6))
    FB, FN, FL = FD[f"{inst}:FB"], FD[f"{inst}:FN"], FD[f"{inst}:FL"]
    ax.step(FB[:, 0], FB[:, 1], where="post", color="k", lw=1.4, label="optimized")
    ax.step(FN[:, 0], FN[:, 1], where="post", color="0.55", lw=1.1, ls="--", label="optimized, no re-inspection")
    sty = [("Fe-SMA top-k, inspect rest +re-insp", "0.2", "-.", "Fe-SMA top-k, inspect rest, re-inspect"),
           ("inspect top-k +re-insp", "0.45", ":", "inspect top-k, re-inspect")]
    for lab, col, ls, txt in sty:
        G = FD[f"{inst}:fam:{lab}"]; G = G[np.argsort(G[:, 0])]
        ax.plot(G[:, 0], G[:, 1], color=col, ls=ls, lw=1.0, marker=".", ms=3, label=txt)
    L = FL[np.argsort(FL[:, 0])]
    ax.plot(L[:, 0], L[:, 1], "o", ms=3, mfc="white", mec="0.0", mew=0.6, label="risk-ladder rule")
    ax.axhline(0.01, color="0.6", lw=0.6, zorder=0)
    ax.text(248, 0.0106, "1 % target", ha="right", va="bottom", fontsize=6.3, color="0.35")
    ax.set_yscale("log"); ax.set_xlim(0, 250); ax.set_ylim(1.2e-3, 0.25)
    ax.set_xlabel("total cost [kEUR]"); ax.set_ylabel(r"$P_{sys}$ in 15-yr extension")
    ax.legend(loc="upper right", fontsize=6.3)
    fs.clean(ax); fs.save(fig, "fig05_a")

    # plan at P_sys <= 1 %
    I = Instance(inst)
    a = np.array(N["single"][inst]["plan1"]["A"])
    z = np.array([d["z"] for d in I.dets]); p0 = I.s1[:, 0]
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.6))
    off = np.zeros(len(z)); off[2] = 1.7                       # the two door edges share a height
    for i in range(I.nd):
        ax.barh(z[i] + off[i], p0[i] * 100, height=1.5, color=ACT_GREY[a[i] % 6], edgecolor="k", lw=0.4,
                hatch="////" if a[i] >= 6 else None)
    used = sorted({int(x % 6) for x in a})
    hs = [Patch(facecolor=ACT_GREY[k], edgecolor="k", lw=0.4, label=ACT[k]) for k in used]
    hs.append(Patch(facecolor="1.0", edgecolor="k", lw=0.4, hatch="////", label="+ re-inspection"))
    ax.legend(handles=hs, loc="upper right", fontsize=6.3)
    ax.set_xscale("log"); ax.set_xlim(1e-4, 30)
    ax.set_xlabel(r"detail $P_f$ without action [%]"); ax.set_ylabel("height [m]"); ax.set_ylim(-2, 90)
    fs.clean(ax); fs.save(fig, "fig05_b")

    # re-inspection saving vs P
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.6))
    for inst in INSTS:
        FB, FN = FD[f"{inst}:FB"], FD[f"{inst}:FN"]
        hi = min(0.1, N["single"][inst]["P_none"] * 0.9)
        lv = np.geomspace(max(FB[:, 1].min(), FN[:, 1].min()) * 1.05, hi, 30)
        sv = [100 * (cost_at(FN, p) - cost_at(FB, p)) / cost_at(FN, p) for p in lv]
        ax.plot(lv, sv, marker=IMK[inst], ms=2.5, mfc="white", color=IGR[inst], lw=0.8, label=ILAB[inst])
    ax.set_xscale("log"); ax.set_ylim(0, 80); ax.set_xlim(1e-3, 0.06)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"target $P_{sys}$"); ax.set_ylabel("saving from re-inspection [%]")
    ax.legend(loc="lower left", fontsize=6.5, ncol=2)
    fs.clean(ax); fs.save(fig, "fig05_c")


# ------------------------------------------------------------------ Fig. 6 timing
def fig06():
    import v3
    from studies import rule_plans
    I = Instance("A24t")
    AR = np.vstack(list(rule_plans(I).values()))
    allA = np.vstack([v3.plans_of(I, "A24u", s) for s in v3.SETS] + [AR])
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.5))
    sty = {"free": ("k", "-", 1.4, "time chosen per detail"), "T5": ("0.25", "--", 1.0, "all at 5 yr"),
           "T7.5": ("0.45", ":", 1.2, "all at 7.5 yr"), "T10": ("0.6", "-.", 1.0, "all at 10 yr"),
           "none": ("0.75", "-", 1.0, "no re-inspection")}
    for s in v3.SETS:
        _, F = v3.best_known(I, allA[v3.allowed(allA, s)])
        col, ls, lw, lab = sty[s]
        ax.step(F[:, 0], F[:, 1], where="post", color=col, ls=ls, lw=lw, label=lab)
    ax.set_yscale("log"); ax.set_xlim(0, 200); ax.set_ylim(1.2e-3, 0.2)
    ax.set_xlabel("total cost [kEUR]"); ax.set_ylabel(r"$P_{sys}$ in 15-yr extension")
    ax.legend(loc="upper right", fontsize=6.5)
    fs.clean(ax); fs.save(fig, "fig06_a")

    fig, ax = plt.subplots(figsize=(fs.HALF, 2.5))
    keys = [("A24t", "case A"), ("W24t", "case W"), ("B24t", "case B"), ("A24Lt", "case L")]
    x = np.arange(len(keys)); w = 0.26
    for j, (s, col, hat, lab) in enumerate((("T7.5", "0.75", "////", "all at 7.5 yr"),
                                           ("T10", "0.45", None, "all at 10 yr"), ("none", "0.15", None, "no re-inspection"))):
        v = [N["v3"][k]["fixed_vs_free"][s] if s != "none" else N["v3"][k]["free_vs_none"] / (1 - N["v3"][k]["free_vs_none"] / 100)
             for k, _ in keys]
        ax.bar(x + (j - 1) * w, v, w, color=col, hatch=hat, edgecolor="k", lw=0.4, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys], fontsize=7.5)
    ax.set_ylabel("extra cost vs best timing [%]")
    ax.set_ylim(0, 125); ax.legend(loc="upper left", fontsize=6.5, ncol=2)
    fs.clean(ax, grid_y=True); fs.save(fig, "fig06_b")


# ------------------------------------------------------------------ Fig. 7 sensitivity, POD, ULS, ladder
PNAME = {"c_insp": "inspection cost", "c_hfmi": "HFMI cost", "c_fes": "Fe-SMA cost", "c_int": "internal access",
         "c_ext": "rope access", "c_reinsp": "mid-term inspection cost", "c_lp": "lost production",
         "pod_x0": r"POD $a_{50}$", "pod_b": "POD slope", "pod2_x0_patch": r"POD $a_{50}$ through patch",
         "r_H": "HFMI stress factor", "r_F": "Fe-SMA stress factor", "p_db": "Fe-SMA debonding",
         "T1": "re-inspection time"}


def fig07():
    s = N["sens"]["rows"]
    params = list(PNAME)
    lo = np.array([s[p + "_lo"]["change1"] for p in params]); hi = np.array([s[p + "_hi"]["change1"] for p in params])
    o = np.argsort(np.maximum(np.abs(lo), np.abs(hi)))
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.9))
    y = np.arange(len(params))
    ax.barh(y, lo[o], color="0.75", edgecolor="k", lw=0.4, label="low value")
    ax.barh(y, hi[o], color="0.3", edgecolor="k", lw=0.4, label="high value")
    ax.set_yticks(y); ax.set_yticklabels([PNAME[params[k]] for k in o], fontsize=7.5)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel(r"change of cost at $P_{sys}$ = 1 % [%]")
    ax.legend(loc="lower right", fontsize=6.5)
    ax.set_xlim(-40, 85)
    fs.clean(ax); fs.save(fig, "fig07_a")

    fig, ax = plt.subplots(figsize=(fs.HALF, 2.4))
    P = N["pod"]
    xs = sorted(P, key=float)
    a50 = np.array([float(k) for k in xs])
    c1 = np.array([P[k]["c1"] for k in xs]); cn = np.array([P[k]["c1_none"] for k in xs])
    ok = cn < 250
    ax.plot(a50, c1, "o-", color="k", ms=3.5, mfc="k", label="with re-inspection")
    ax.plot(a50[ok], cn[ok], "s--", color="0.45", ms=3.5, mfc="white", label="without re-inspection")
    for x in a50[~ok]:
        ax.annotate("1 % not\nreachable", (x, 205), ha="center", fontsize=6.5, color="0.3")
        ax.plot([x], [190], marker="v", color="0.45", ms=4)
    ax.set_xlabel(r"POD $a_{50}$ [mm]"); ax.set_ylabel(r"cost at $P_{sys}$ = 1 % [kEUR]")
    ax.set_ylim(0, 230); ax.set_xlim(0, 3.3)
    ax.legend(loc="lower right", fontsize=6.5)
    fs.clean(ax); fs.save(fig, "fig07_b")

    fig, ax = plt.subplots(figsize=(fs.HALF, 2.4))
    U = N["uls"]
    x = np.arange(2)
    un = np.array([1 / U["A24u"]["under_med"], 1 / U["A24L"]["under_med"]])
    unm = np.array([1 / U["A24u"]["under_min"], 1 / U["A24L"]["under_min"]])
    ax.bar(x, un, 0.5, color=["0.75", "0.35"], edgecolor="k", lw=0.4,
           yerr=np.vstack([np.zeros(2), unm - un]), error_kw=dict(lw=0.6, capsize=3))
    for k, inst in enumerate(("A24u", "A24L")):
        ax.text(k, unm[k] + 0.12, f"ULS share of $P_{{sys}}$:\n{100 * U[inst]['share_med']:.0f} % (max {100 * U[inst]['share_max']:.0f} %)",
                ha="center", fontsize=6.5)
    ax.axhline(1, color="0.5", lw=0.6, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([r"$K_{mat}$ = 100 MPa$\sqrt{m}$", r"$K_{mat}$ = 50 MPa$\sqrt{m}$"])
    ax.set_ylabel("true / believed $P_{sys}$ if ULS ignored")
    ax.set_ylim(0, 4.6)
    fs.clean(ax)
    fs.save(fig, "fig07_c")

    fig, ax = plt.subplots(figsize=(fs.HALF, 2.4))
    R = N["scen_rules"]["rows"]
    groups = [("costs", [k for k in R if "|c_" in k]), ("inspection quality", [k for k in R if "pod" in k and "x0=2" not in k
                                                                                and "x0=3" not in k]),
              ("retrofit", [k for k in R if "r_H" in k or "r_F" in k or "p_db" in k]),
              ("timing", [k for k in R if "T1" in k]), ("field POD", [k for k in R if "x0=2" in k or "x0=3" in k])]
    for j, (g, ks) in enumerate(groups):
        lv = [R[k]["ladder_med"] for k in ks]
        fv = [R[k]["family_med"] for k in ks if R[k]["family_med"] is not None]
        ax.plot(np.full(len(lv), j) - 0.12, lv, "o", ms=3, mfc="white", mec="k", lw=0)
        ax.plot(np.full(len(fv), j) + 0.12, fv, "s", ms=3, color="0.45", lw=0)
    for inst in INSTS:
        pass
    ax.axhline(0, color="0.5", lw=0.6, ls=":")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g.replace(" ", "\n") for g, _ in groups], fontsize=6.8)
    ax.set_ylabel("extra cost vs optimized plans [%]")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="k", ms=3, label="risk-ladder rule"),
                       Line2D([], [], marker="s", ls="", color="0.45", ms=3,
                              label="best rule family")], loc="upper right", fontsize=6.3)
    ax.set_ylim(-10, 100)
    fs.clean(ax, grid_y=True); fs.save(fig, "fig07_d")


# ------------------------------------------------------------------ farm cache
def farm_data():
    fn = os.path.join(DATA, "farm_fig.pkl")
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    import plot_farm_overview as pfo
    import importlib
    importlib.reload(fs)
    D = {}
    for f in ("F30", "F12"):
        d = pfo.load(f)
        D[f] = dict(curves=d["curves"], per={m: {k: np.asarray(v) for k, v in d["per"][m].items()} for m in d["per"]},
                    Rq=d["Rq"], ref=d["ref"], run0={m: d["runs"][m][0]["F"] for m in d["runs"]},
                    P_farm=d["P_farm"], P_alone=d["P_alone"], mult=d["F"].mult, members=d["F"].members,
                    low=np.array([d["F"].info[k]["low_toughness"] for k in d["F"].members]),
                    pos=np.array(d["L"]["pos"]), S=d["S"])
    pickle.dump(D, open(fn, "wb"))
    return D


def fig08():
    D = farm_data()
    d = D["F30"]
    pos, m, low = d["pos"], d["mult"], d["low"]
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.7))
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=m, cmap="Greys", vmin=0.55, vmax=1.0, s=55, edgecolors="k",
                    linewidths=0.5)
    ax.scatter(pos[low, 0], pos[low, 1], s=150, facecolors="none", edgecolors="k", linewidths=0.6, linestyle="--")
    for t in range(len(pos)):
        ax.text(pos[t, 0], pos[t, 1], str(d["members"][t]), ha="center", va="center", fontsize=5.5,
                color="w" if m[t] > 0.86 else "k")
    th = np.deg2rad(210.0)
    lo, hi = pos.min(0), pos.max(0)
    tail = np.array([lo[0] - 0.8, lo[1] - 3.9])                       # free lower-left corner
    tip = tail - 4.5 * np.array([np.sin(th), np.cos(th)])              # wind blows towards 30 deg
    ax.annotate("", xy=tip, xytext=tail, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k", mutation_scale=9,
                                                         shrinkA=0, shrinkB=0))
    ax.text(tip[0] + 0.7, 0.5 * (tip[1] + tail[1]), "wind\nfrom 210°", fontsize=7, va="center", linespacing=1.1)
    ax.set_xlim(lo[0] - 2.2, hi[0] + 2.0); ax.set_ylim(lo[1] - 4.6, hi[1] + 2.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("wake damage multiplier", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    fs.save(fig, "fig08_a")

    fig, ax = plt.subplots(figsize=(fs.HALF, 2.7))
    sty = [("k", "-", 1.4), ("0.55", "--", 1.1), ("k", "-", 0.8), ("0.4", "-.", 1.0), ("k", ":", 1.4)]
    lab = {"farm optimum": "farm optimum", "uniform P target": "same tower $P_f$ target",
           "tower by tower": "each tower planned alone", "same plan, all towers": "worst-class plan copied",
           "best rule, all towers": "best rule on every tower"}
    opt = d["curves"]["farm optimum"]; opt = opt[np.argsort(opt[:, 0])]

    def cost_at_en(Fc, e):
        ok = Fc[:, 1] <= e
        return Fc[ok, 0].min() if ok.any() else np.nan
    ev = np.geomspace(0.02, 1.0, 60)
    c0 = np.array([cost_at_en(opt, e) for e in ev])
    for (k, Fc), (col, ls, lw) in zip(d["curves"].items(), sty):
        if k == "farm optimum":
            continue
        c = np.array([cost_at_en(Fc, e) for e in ev])
        ax.plot(ev, 100 * (c / c0 - 1), color=col, ls=ls, lw=lw, label=lab.get(k, k))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.02, 1.0); ax.set_ylim(1, 3000)
    ax.set_xlabel("expected tower failures E[N]"); ax.set_ylabel("extra cost over farm optimum [%]")
    ax.legend(loc="upper left", fontsize=6.2)
    fs.clean(ax); fs.save(fig, "fig08_b")

    S = d["S"]
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.5))
    Pt = 100 * np.array(S["alloc_EN03"]["P_tower"]); Pu = 100 * np.array(S["alloc_uniform_EN03"]["P_tower"])
    ax.scatter(m[~low], Pt[~low], s=12, c="k", label=f"farm optimum ({S['alloc_EN03']['cost']:.0f} kEUR)")
    ax.scatter(m[low], Pt[low], s=16, c="k", marker="x", label=r"farm optimum, $K_{mat}$ 50")
    ax.scatter(m, Pu, s=12, facecolors="none", edgecolors="0.45",
               label=f"same $P_f$ target ({S['alloc_uniform_EN03']['cost']:.0f} kEUR)")
    ax.set_xlabel("wake damage multiplier"); ax.set_ylabel(r"tower $P_f$ at E[N] = 0.3 [%]")
    ax.set_ylim(0.4, 2.0); ax.legend(loc="upper left", fontsize=6.3)
    fs.clean(ax); fs.save(fig, "fig08_c")

    fig, ax = plt.subplots(figsize=(fs.HALF, 2.5))
    for f, mk, col in (("F30", "o", "k"), ("F12", "s", "0.5")):
        pa = np.array(D[f]["S"]["P_any_vs_EN"])
        ax.plot(pa[:, 0], pa[:, 1], marker=mk, ms=3, color=col, mfc="white", lw=0.8,
                label=f"{D[f]['S']['n_towers']} towers")
    zz = np.geomspace(0.01, 3, 50)
    ax.plot(zz, zz, color="0.6", ls=":", lw=0.8, label="P(any) = E[N]")
    ax.plot(zz, 1 - np.exp(-zz), color="0.6", ls="--", lw=0.8, label="independent towers")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.008, 1); ax.set_xlim(0.008, 3)
    ax.set_xlabel("expected tower failures E[N]"); ax.set_ylabel("P(at least one tower fails)")
    ax.legend(loc="upper left", fontsize=6.3)
    fs.clean(ax); fs.save(fig, "fig08_d")


# ------------------------------------------------------------------ Fig. 9 solvers
def fig09():
    B = N["bench"]
    insts = [("A8u", "A, 8 details"), ("A24u", "A"), ("W24u", "W"), ("B24u", "B"), ("A24L", "L"),
             ("A24t", "A, 24 options")]
    meth = ["W", "PBI", "NSGA", "NSGA10"]
    fig, ax = plt.subplots(figsize=(fs.FULL * 0.62, 2.4))
    x = np.arange(len(insts)); w = 0.2
    for j, mth in enumerate(meth):
        st = fs.style(mth)
        v = np.array([1 - B[k][mth]["HV"] for k, _ in insts])
        q = np.array([[1 - B[k][mth]["HVq"][1], 1 - B[k][mth]["HVq"][0]] for k, _ in insts])
        ax.bar(x + (j - 1.5) * w, v, w, color=st["face"], hatch=st["hatch"], edgecolor="k", lw=0.4, label=st["label"],
               yerr=np.vstack([v - q[:, 0], q[:, 1] - v]), error_kw=dict(lw=0.5, capsize=1.2))
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([l for _, l in insts], fontsize=7, rotation=15)
    ax.set_ylabel("hypervolume gap, 1 - HV ratio"); ax.set_ylim(5e-4, 0.05)
    ax.legend(loc="upper left", fontsize=6.3, ncol=2)
    fs.clean(ax); fs.save(fig, "fig09_a")

    D = farm_data()
    fig, ax = plt.subplots(figsize=(fs.FULL * 0.36, 2.4))
    for f, filled in (("F30", True), ("F12", False)):
        for mth in meth:
            st = fs.style(mth); p = D[f]["per"][mth]
            ax.scatter(p["t"], p["gap"], marker=st["marker"], s=9, facecolors=st["face"] if filled else "white",
                       edgecolors="k", linewidths=0.35, label=st["label"] if filled else None)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("time per front [s]"); ax.set_ylabel("cost gap to best-known front [%]")
    ax.set_ylim(0.15, 200)
    ax.legend(loc="center right", fontsize=6, handletextpad=0.2)
    ax.text(0.03, 0.97, "filled: 30 towers\nopen: 12 towers", transform=ax.transAxes, fontsize=6.3, va="top")
    fs.clean(ax); fs.save(fig, "fig09_b")


ALL = dict(fig03=fig03, fig04=fig04, fig05=fig05, fig06=fig06, fig07=fig07, fig08=fig08, fig09=fig09)

if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        ALL[k]()
        print("done", k, flush=True)
