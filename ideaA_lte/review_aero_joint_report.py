"""Summary and figure of two reviewer checks: OpenFAST time-domain loads vs the spectral model, and
the joint uncertainty of costs, detection and retrofit performance (40 Latin hypercube samples).

  python review_aero_joint_report.py   -> results/ideaA/review/aero_joint_summary.json
                                          results/ideaA/review/figs/aero_joint.(pdf|png)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "paper_ideaA", "scripts"))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import farm  # noqa: E402

RES = os.path.join(ROOT, "results", "ideaA")
AERO = os.path.join(RES, "aero", "aero_summary.json")
JD = os.path.join(RES, "review", "joint")
OUTJ = os.path.join(RES, "review", "aero_joint_summary.json")
FIGD = os.path.join(RES, "review", "figs")
os.makedirs(FIGD, exist_ok=True)
SITE_OF = {"I14": "B", "I16": "A", "I18": "W", "wake": "A"}


def aero():
    d = json.load(open(AERO))
    dets = d["dets"]
    z = np.array([q["z"] for q in dets])
    FAT = np.array([q["FAT"] for q in dets])
    out = dict(per_class={})
    for cls, s in SITE_OF.items():
        om = np.array(d["aero"][cls]["omega"])
        sp = np.array(d["spectral"][s])
        r = om / sp
        D_of = om / FAT ** 3
        D_sp = sp / FAT ** 3
        gov = z < 40                                  # details that carry the plan (door, lower girths, flange)
        out["per_class"][cls] = dict(site=s, ratio=r.tolist(), median=float(np.median(r)),
                                     ratio_door=float(r[1]), ratio_base=float(r[0]),
                                     ratio_below40m=[float(r[gov].min()), float(r[gov].max())],
                                     ratio_top=float(r[-1]),
                                     rank_spearman=float(spearmanr(D_of, D_sp)[0]),
                                     top_damage_vs_door_OF=float(D_of[-1] / D_of[1]),
                                     max_damage_above40m_vs_door_OF=float(D_of[~gov].max() / D_of[1]))
    # I^3 scaling check: sites B and W share the Weibull wind, Iref 0.14 vs 0.18
    rOF = np.array(d["aero"]["I18"]["omega"]) / np.array(d["aero"]["I14"]["omega"])
    rSP = np.array(d["spectral"]["W"]) / np.array(d["spectral"]["B"])
    out["I_scaling"] = dict(OF_W_over_B_door=float(rOF[1]), OF_median=float(np.median(rOF)),
                            spectral_door=float(rSP[1]), I_cubed=(0.18 / 0.14) ** 3,
                            OF_exponent_door=float(np.log(rOF[1]) / np.log(0.18 / 0.14)))
    # wake: OpenFAST meandering wake at 7 D (all directions waked) vs Frandsen effective turbulence, m = 3
    Iw = float(farm.i_wake(7.0))
    frand = (Iw / farm.I0) ** 3
    w = np.array(d["aero"]["wake"]["omega"]) / np.array(d["aero"]["I16"]["omega"])
    out["wake"] = dict(I_frandsen_7D=Iw, frandsen_multiplier=float(frand), OF_multiplier_door=float(w[1]),
                       OF_multiplier_median=float(np.median(w)), OF_multiplier_below40m=[float(w[z < 40].min()),
                                                                                       float(w[z < 40].max())])
    return out, z, d


def joint():
    J = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(JD, "*.json")))]
    n = len(J)
    opt = np.array([j["opt"]["cost"] for j in J if j["opt"]])
    optP = np.array([j["opt"]["P"] for j in J if j["opt"]])
    noms = np.array([[j["nominal_plan"]["cost"], j["nominal_plan"]["P"]] for j in J])
    lad = np.array([[j["ladder"]["cost"], j["ladder"]["P"]] for j in J])
    nore = [j["opt_noreinsp"] for j in J]
    with_both = [(j["opt"]["cost"], j["opt_noreinsp"]["cost"]) for j in J if j["opt"] and j["opt_noreinsp"]]
    saving = np.array([1 - a / b for a, b in with_both])
    mix = {k: [j["opt"][k] for j in J if j["opt"]] for k in ("fesma", "hfmi", "none", "reinsp")}
    keys = list(J[0]["sample"])
    X = np.array([[j["sample"][k] for k in keys] for j in J if j["opt"]])
    rho = {k: float(spearmanr(X[:, i], opt)[0]) for i, k in enumerate(keys)}
    pct = lambda a: [float(np.percentile(a, q)) for q in (5, 50, 95)]          # noqa: E731
    out = dict(n=n, n_opt_feasible=int(len(opt)), opt_cost_p5_50_95=pct(opt), opt_P_max=float(optP.max()),
               nominal_cost_p5_50_95=pct(noms[:, 0]), nominal_P_p5_50_95=pct(noms[:, 1]),
               nominal_P_over_1pct=int((noms[:, 1] > 0.01).sum()), nominal_P_max=float(noms[:, 1].max()),
               ladder_cost_p5_50_95=pct(lad[:, 0]), ladder_P_p5_50_95=pct(lad[:, 1]),
               ladder_P_over_0p5pct=int((lad[:, 1] > 0.005).sum()), ladder_P_over_1pct=int((lad[:, 1] > 0.01).sum()),
               n_noreinsp_feasible=int(sum(x is not None for x in nore)),
               reinsp_saving_p5_50_95=pct(saving) if len(saving) else None,
               reinsp_in_opt_min=int(min(mix["reinsp"])),
               mix_median={k: float(np.median(v)) for k, v in mix.items()},
               P_none=float(J[0]["P_none"]), spearman_cost=rho)
    return out, J, keys, rho


def figure(a, z, d, jo, J, keys, rho):
    fig, ax = plt.subplots(2, 2, figsize=(fs.FULL, 4.6))
    # (a) omega ratio vs height
    a0 = ax[0, 0]
    sty = {"I14": ("0.6", "-", "o", "site B, $I$ = 0.14"), "I16": ("0.0", "-", "s", "site A, $I$ = 0.16"),
           "I18": ("0.35", "--", "^", "site W, $I$ = 0.18"), "wake": ("0.0", ":", "D", "site A, 7$D$ wake")}
    for cls, (c, ls, mk, lb) in sty.items():
        a0.plot(a["per_class"][cls]["ratio"], z, color=c, ls=ls, marker=mk, ms=2.5, lw=0.8, mfc="white", label=lb)
    a0.axvline(1, color="0.5", lw=0.5)
    a0.set_xscale("log"); a0.set_xlim(0.5, 40)
    a0.set_xlabel(r"$\Omega_\mathrm{OpenFAST}\,/\,\Omega_\mathrm{spectral}$"); a0.set_ylabel("height $z$ [m]")
    a0.legend(loc="lower right", fontsize=5.5, frameon=False)
    a0.set_title("(a) annual damage sum, time domain vs spectral", fontsize=6.5, loc="left")
    fs.clean(a0)
    # (b) damage share per detail, site A
    a1 = ax[0, 1]
    FAT = np.array([q["FAT"] for q in d["dets"]])
    Dof = np.array(d["aero"]["I16"]["omega"]) / FAT ** 3
    Dsp = np.array(d["spectral"]["A"]) / FAT ** 3
    a1.plot(Dsp / Dsp[1], z, color="0.0", lw=0.8, marker="s", ms=2.5, mfc="white", label="spectral")
    a1.plot(Dof / Dof[1], z, color="0.5", lw=0.8, ls="--", marker="o", ms=2.5, label="OpenFAST")
    a1.set_xscale("log"); a1.set_xlim(1e-3, 2)
    a1.set_xlabel(r"$\Omega/\Delta\sigma_C^3$, relative to the door"); a1.set_ylabel("height $z$ [m]")
    a1.legend(loc="lower left", fontsize=5.5, frameon=False)
    a1.set_title("(b) damage ranking of the details, site A", fontsize=6.5, loc="left")
    fs.clean(a1)
    # (c) joint: cost vs P of the three plans per sample
    a2 = ax[1, 0]
    for key, mk, c, lb in (("nominal_plan", "o", "white", "nominal 1 % plan, re-evaluated"),
                           ("opt", "s", "0.0", "re-optimized, $P\\leq$1 %"),
                           ("ladder", "^", "0.55", "risk ladder (0.5 %)")):
        pts = np.array([[j[key]["cost"], j[key]["P"]] for j in J if j[key]])
        a2.scatter(pts[:, 0], 100 * pts[:, 1], s=9, marker=mk, facecolor=c, edgecolor="0.0", lw=0.4, label=lb)
    a2.axhline(1.0, color="0.4", lw=0.5, ls="--"); a2.axhline(0.5, color="0.6", lw=0.5, ls=":")
    a2.set_xlabel("plan cost [kEUR]"); a2.set_ylabel(r"$P_\mathrm{sys}$, 15 yr [%]")
    a2.set_ylim(0, 3.0)
    a2.legend(loc="upper right", fontsize=5.5, frameon=False)
    a2.set_title(f"(c) {jo['n']} joint samples: cost and risk", fontsize=6.5, loc="left")
    fs.clean(a2)
    # (d) rank correlation of the optimized cost with each input
    a3 = ax[1, 1]
    lab = dict(c_insp="inspection cost", c_hfmi="HFMI cost", c_fes="Fe-SMA cost", c_int="internal access",
               c_ext="external access", c_reinsp="re-inspection cost", c_lp="lost production",
               pod_x0="POD size $a_0$", pod_b="POD slope", p_db="Fe-SMA debond prob.",
               r_F="Fe-SMA stress ratio", r_H="HFMI stress ratio")
    o = np.argsort([abs(rho[k]) for k in keys])
    yy = np.arange(len(keys))
    a3.barh(yy, [rho[keys[i]] for i in o], color="0.45", height=0.6)
    a3.set_yticks(yy); a3.set_yticklabels([lab[keys[i]] for i in o], fontsize=5.5)
    a3.axvline(0, color="0.0", lw=0.5); a3.set_xlim(-1, 1)
    a3.set_xlabel("rank correlation with optimized cost")
    a3.set_title("(d) what drives the optimized cost", fontsize=6.5, loc="left")
    fs.clean(a3)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGD, f"aero_joint.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    a, z, d = aero()
    jo, J, keys, rho = joint()
    json.dump(dict(aero=a, joint=jo), open(OUTJ, "w"), indent=1)
    figure(a, z, d, jo, J, keys, rho)
    print(json.dumps(dict(aero={k: v for k, v in a.items() if k != "per_class"},
                          per_class={k: {kk: vv for kk, vv in v.items() if kk != "ratio"}
                                     for k, v in a["per_class"].items()}, joint=jo), indent=1))
