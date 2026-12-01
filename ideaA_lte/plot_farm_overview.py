"""Overview figures of the v4 farm study (greyscale).

  python plot_farm_overview.py    -> figs/farm_overview_setup.png|pdf, figs/farm_overview_results.png|pdf
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rbi
from farm import FOUT
from farm_opt import Farm, METHODS, baselines, _nd, _cost_at
from mooce.pareto import nd_mask, hypervolume, normalize
from problem import OUT

FARMS = ("F30", "F12")
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "hatch.linewidth": 0.5})
MK = {"W": "o", "PBI": "s", "NSGA": "^", "NSGA10": "v"}
GR = {"W": "0.0", "PBI": "0.35", "NSGA": "0.6", "NSGA10": "0.8"}


def load(farm):
    F = Farm(farm)
    S = json.load(open(os.path.join(FOUT, f"{farm}_summary.json")))
    L = json.load(open(os.path.join(FOUT, f"{farm}_layout.json")))
    ref = np.load(os.path.join(FOUT, f"{farm}_ref.npz"))
    runs = {m: [np.load(os.path.join(FOUT, f"{farm}_{m}_s{s}.npz")) for s in range(20)] for m in METHODS}
    allA = np.unique(np.vstack([ref["A"]] + [r["A"] for m in METHODS for r in runs[m]]), axis=0)
    G = F.F_fast(allA)
    Rq = G[nd_mask(G)]; Rq = Rq[np.argsort(Rq[:, 0])]
    lo, hi = Rq.min(0), Rq.max(0)
    hv_ref = hypervolume(normalize(Rq, lo, hi), np.ones(2) * 1.1)
    per = {}
    for m in METHODS:
        hv, gap, tt = [], [], []
        for r in runs[m]:
            hv.append(hypervolume(normalize(r["F"], lo, hi), np.ones(2) * 1.1) / hv_ref)
            gg = np.array([100 * (_cost_at(r["F"], q[1]) - q[0]) / q[0] for q in Rq if q[0] > 1])
            gap.append(np.median(gg[np.isfinite(gg)]))
            tt.append(float(r["time"]))
        per[m] = dict(hv=np.array(hv), gap=np.array(gap), t=np.array(tt))
    B = baselines(F)
    curves = {"farm optimum": np.array(S["opt_front"])}
    short = {"uniform reliability target": "uniform P target", "tower-by-tower (own mobilisation)": "tower by tower",
             "same plan everywhere": "same plan, all towers", "best rule on every tower": "best rule, all towers"}
    for lab, Ab in B.items():
        _, Fb = _nd(Ab, F.F_exact(Ab))
        curves[short[lab]] = Fb
    A0 = np.zeros((1, F.T * F.nd), int)
    P_farm = F.tower_P(A0)[0]
    P_alone = np.zeros(F.T)
    for t in range(F.T):
        tab = dict(F.I[F.members[t]].tab)
        tab["w"] = (tab["wU_tower"][:, None] * tab["wG"][None, :]).ravel()
        P_alone[t] = rbi.psys_exact(tab, A0[:, t * F.nd:(t + 1) * F.nd])[0]
    return dict(F=F, S=S, L=L, runs=runs, Rq=Rq, per=per, curves=curves, P_farm=P_farm, P_alone=P_alone,
                ref=F.F_fast(ref["A"]))


def fig_setup(D):
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.3))
    for row, farm in enumerate(FARMS):
        d = D[farm]; F, L = d["F"], d["L"]
        pos = np.array(L["pos"])
        low = np.array([F.info[k]["low_toughness"] for k in F.members])
        # (a) layout, shade = wake multiplier, number = class
        a = ax[row, 0]
        sc = a.scatter(pos[:, 0], pos[:, 1], c=F.mult, cmap="Greys", vmin=0.6, vmax=1.0, s=90 * (12 / F.T) ** 0.5,
                       edgecolors="k", linewidths=0.5)
        for t in range(F.T):
            a.text(pos[t, 0], pos[t, 1], str(F.members[t]), ha="center", va="center", fontsize=4.5,
                   color="w" if F.mult[t] > 0.85 else "k", fontweight="bold" if low[t] else "normal")
        a.scatter(pos[low, 0], pos[low, 1], s=180 * (12 / F.T) ** 0.5, facecolors="none", edgecolors="k",
                  linewidths=0.6, linestyle="--")
        th = np.deg2rad(210.0); c0 = pos.mean(0)
        lo_ = pos.min(0)
        a.annotate("", xy=lo_ + np.array([4.0, 4.0]), xytext=lo_ + np.array([4.0, 4.0]) + 4 * np.array([np.sin(th), np.cos(th)]),
                   arrowprops=dict(arrowstyle="->", lw=0.7))
        a.text(lo_[0] + 0.5, lo_[1] - 1.5, "wind 210°", fontsize=5)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"({'ae'[row]}) {farm}: wake multiplier", fontsize=6.5)
        a.text(0.5, -0.04, "number = class, dashed = K$_{mat}$ 50", transform=a.transAxes, ha="center", va="top",
               fontsize=5.3)
        plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02).ax.tick_params(labelsize=5.5)
        # (b) classes
        b = ax[row, 1]
        info = sorted(F.info, key=lambda c: c["mult"])
        x = np.arange(len(info))
        b.bar(x, [c["n"] for c in info], color=["0.3" if c["low_toughness"] else "0.75" for c in info],
              edgecolor="k", lw=0.4)
        for i, c in enumerate(info):
            b.text(i, c["n"] + 0.2, f"{c['mult']:.2f}", ha="center", fontsize=4.8, rotation=90, va="bottom")
        b.set_xticks(x); b.set_xticklabels([c["k"] for c in info], fontsize=5.5)
        b.set_xlabel("class (sorted by multiplier)"); b.set_ylabel("towers")
        b.set_ylim(0, max(c["n"] for c in info) * 1.45)
        b.bar([0], [0], color="0.75", edgecolor="k", lw=0.4, label="K$_{mat}$ normal")
        b.bar([0], [0], color="0.3", edgecolor="k", lw=0.4, label="K$_{mat}$ 50")
        b.legend(frameon=False, fontsize=5.5, loc="upper left")
        b.set_title(f"({'bf'[row]}) tower classes (label: mult.)", fontsize=6.5)
        # (c) U posterior
        c = ax[row, 2]
        tab = F.I[0].tab
        U = tab["U"]; pr = np.exp(-0.5 * U ** 2); pr /= pr.sum()
        c.plot(U, pr, color="0.6", ls=":", label="prior")
        c.plot(U, tab["wU_tower"], color="0.35", ls="--", label="one tower survived")
        c.plot(U, tab["wU"], color="k", label=f"all {F.T} survived")
        c.set_xlabel("common load/model variable U"); c.set_ylabel("weight")
        c.set_xlim(-4, 4); c.legend(frameon=False, fontsize=5.5, loc="upper left"); c.set_title(f"({'cg'[row]}) farm survival evidence", fontsize=6.5)
        # (d) no-action P alone vs farm
        e = ax[row, 3]
        e.scatter(F.mult[~low], 100 * d["P_alone"][~low], s=10, facecolors="none", edgecolors="0.4", label="tower alone")
        e.scatter(F.mult[~low], 100 * d["P_farm"][~low], s=10, c="k", label="farm posterior")
        e.scatter(F.mult[low], 100 * d["P_alone"][low], s=14, marker="x", c="0.5")
        e.scatter(F.mult[low], 100 * d["P_farm"][low], s=14, marker="x", c="k", label="K$_{mat}$ 50")
        e.set_xlabel("wake multiplier"); e.set_ylabel("P$_f$ no action, 15 yr [%]")
        e.legend(frameon=False, fontsize=5.5)
        e.set_title(f"({'dh'[row]}) no-action risk, E[N]={d['P_farm'].sum():.2f}", fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "figs", f"farm_overview_setup.{ext}"), dpi=200)


def fig_results(D):
    fig, ax = plt.subplots(3, 3, figsize=(7.4, 7.2))
    sty = [("k", "-", 1.4), ("0.45", "--", 1.0), ("0.3", ":", 1.1), ("0.6", "-.", 1.0), ("0.2", (0, (1, 3)), 1.0)]
    # row 1: fronts vs baselines (F30, F12) and savings
    for j, farm in enumerate(FARMS):
        a = ax[0, j]; cv = D[farm]["curves"]
        for (lab, Fc), (col, ls, lw) in zip(cv.items(), sty):
            a.step(Fc[:, 0], Fc[:, 1], where="post", color=col, ls=ls, lw=lw, label=lab)
        a.set_yscale("log"); a.set_xlim(0, np.percentile(cv["farm optimum"][:, 0], 90))
        a.set_ylim(cv["farm optimum"][:, 1].min() * 0.8, 3)
        a.set_xlabel("farm total cost [kEUR]"); a.set_ylabel("E[N] tower failures, 15 yr")
        a.legend(frameon=False, fontsize=5.3, loc="upper right")
        a.set_title(f"({'ab'[j]}) {farm}: farm plan vs baselines", fontsize=7)
    b = ax[0, 2]
    labs = list(D["F30"]["S"]["baselines"].keys())
    short = ["uniform\nP target", "tower by\ntower", "same plan\nall", "best rule\nall"]
    x = np.arange(len(labs)); w = 0.38
    for i, (farm, col, hat) in enumerate((("F30", "0.35", None), ("F12", "0.8", "////"))):
        bl = D[farm]["S"]["baselines"]
        med = np.array([bl[l]["saving_med"] for l in labs]); rg = np.array([bl[l]["saving_range"] for l in labs])
        b.bar(x + (i - 0.5) * w, med, w, color=col, hatch=hat, edgecolor="k", lw=0.4, label=farm,
              yerr=np.vstack([med - rg[:, 0], rg[:, 1] - med]), error_kw=dict(lw=0.5, capsize=1.5))
    b.set_xticks(x); b.set_xticklabels(short, fontsize=5.5); b.set_ylabel("saving of farm optimum [%]")
    b.legend(frameon=False, fontsize=6); b.set_title("(c) saving vs baselines\n(median, range E[N] 0.02-1)", fontsize=7)
    # row 2: P_any vs E[N], risk allocation, cost at targets
    c = ax[1, 0]
    for farm, mk in (("F30", "o"), ("F12", "s")):
        pa = np.array(D[farm]["S"]["P_any_vs_EN"])
        c.plot(pa[:, 0], pa[:, 1], marker=mk, ms=3, color="k" if farm == "F30" else "0.5", mfc="white", lw=0.8, label=farm)
    z = np.geomspace(0.01, 3, 50)
    c.plot(z, z, color="0.6", ls=":", lw=0.8, label="P(any) = E[N]")
    c.plot(z, 1 - np.exp(-z), color="0.6", ls="--", lw=0.8, label="independent towers")
    c.set_xscale("log"); c.set_yscale("log"); c.set_ylim(0.008, 1)
    c.set_xlabel("E[N]"); c.set_ylabel("P(any tower fails)")
    c.legend(frameon=False, fontsize=5.5); c.set_title("(d) farm risk measures", fontsize=7)
    for j, farm in enumerate(FARMS):
        e = ax[1, 1 + j]; d = D[farm]; F = d["F"]; S = d["S"]
        low = np.array(S["alloc_EN03"]["low"])
        Pt = 100 * np.array(S["alloc_EN03"]["P_tower"]); Pu = 100 * np.array(S["alloc_uniform_EN03"]["P_tower"])
        e.scatter(F.mult[~low], Pt[~low], s=12, c="k", label=f"farm optimum ({S['alloc_EN03']['cost']:.0f} kEUR)")
        e.scatter(F.mult[low], Pt[low], s=16, c="k", marker="x", label="  same, K$_{mat}$ 50")
        e.scatter(F.mult, Pu, s=12, facecolors="none", edgecolors="0.5",
                  label=f"uniform target ({S['alloc_uniform_EN03']['cost']:.0f} kEUR)")
        e.set_xlabel("wake multiplier"); e.set_ylabel("tower P [%]")
        e.set_ylim(min(Pt.min(), Pu.min()) * 0.85, max(Pt.max(), Pu.max()) * 1.35)
        e.legend(frameon=False, fontsize=5.3, loc="upper left")
        e.set_title(f"({'ef'[j]}) {farm}: risk allocation at E[N]=0.3", fontsize=7)
    # row 3: solver fronts (F30, QUBO space), HV per seed, time vs gap
    g = ax[2, 0]; d = D["F30"]
    g.plot(d["Rq"][:, 0], d["Rq"][:, 1], color="0.8", lw=3, label="best-known")
    g.plot(d["ref"][:, 0], d["ref"][:, 1], ".", ms=1.5, color="0.5", label="decomposition ref.")
    for m in METHODS:
        Fm = d["runs"][m][0]["F"]; Fm = Fm[np.argsort(Fm[:, 0])]
        g.plot(Fm[:, 0], Fm[:, 1], marker=MK[m], ms=2, lw=0, color=GR[m], mfc="white" if m != "W" else "k",
               mec="k" if m in ("W", "PBI") else GR[m], mew=0.4, label=m)
    g.set_yscale("log"); g.set_xlim(0, np.percentile(d["Rq"][:, 0], 95))
    g.set_xlabel("farm cost [kEUR]"); g.set_ylabel("R2 risk sum (QUBO)")
    g.legend(frameon=False, fontsize=5.3); g.set_title("(g) F30 fronts, seed 0", fontsize=7)
    h = ax[2, 1]
    data, pos, lab = [], [], []
    for i, m in enumerate(METHODS):
        for j, farm in enumerate(FARMS):
            data.append(D[farm]["per"][m]["hv"]); pos.append(i * 3 + j); lab.append(m)
    bp = h.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=True,
                   flierprops=dict(ms=1.5), medianprops=dict(color="k", lw=0.8))
    for k, p in enumerate(bp["boxes"]):
        p.set_facecolor("0.4" if k % 2 == 0 else "0.85"); p.set_linewidth(0.5)
    h.set_xticks([i * 3 + 0.5 for i in range(len(METHODS))]); h.set_xticklabels(METHODS, fontsize=6)
    h.set_ylabel("HV / HV(best-known)")
    h.bar([0], [0], color="0.4", label="F30"); h.bar([0], [0], color="0.85", label="F12")
    h.legend(frameon=False, fontsize=5.5, loc="lower left"); h.set_ylim(0.88, 1.002)
    h.set_title("(h) front quality, 20 seeds", fontsize=7)
    k = ax[2, 2]
    for farm, ls in (("F30", "-"), ("F12", "--")):
        for m in METHODS:
            p = D[farm]["per"][m]
            k.scatter(p["t"], p["gap"], marker=MK[m], s=8, facecolors=GR[m] if farm == "F30" else "white",
                      edgecolors="k", linewidths=0.3, label=f"{m}" if farm == "F30" else None)
    k.set_xscale("log"); k.set_yscale("log")
    k.set_xlabel("time per front [s]"); k.set_ylabel("cost gap to best-known [%]")
    k.legend(frameon=False, fontsize=5.5, loc="center right")
    k.text(0.03, 0.97, "filled: F30, open: F12", transform=k.transAxes, fontsize=5.5, va="top")
    k.set_title("(i) speed vs accuracy per seed", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "figs", f"farm_overview_results.{ext}"), dpi=200)


if __name__ == "__main__":
    D = {f: load(f) for f in FARMS}
    fig_setup(D)
    fig_results(D)
    print("done")
