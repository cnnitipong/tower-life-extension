from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

import farm

RES = os.path.join(ROOT, "results", "ideaA")
AERO = os.path.join(RES, "aero", "aero_summary.json")
JD = os.path.join(RES, "review", "joint")
OUTJ = os.path.join(RES, "review", "aero_joint_summary.json")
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
        gov = z < 40
        out["per_class"][cls] = dict(site=s, ratio=r.tolist(), median=float(np.median(r)),
                                     ratio_door=float(r[1]), ratio_base=float(r[0]),
                                     ratio_below40m=[float(r[gov].min()), float(r[gov].max())],
                                     ratio_top=float(r[-1]),
                                     rank_spearman=float(spearmanr(D_of, D_sp)[0]),
                                     top_damage_vs_door_OF=float(D_of[-1] / D_of[1]),
                                     max_damage_above40m_vs_door_OF=float(D_of[~gov].max() / D_of[1]))
    rOF = np.array(d["aero"]["I18"]["omega"]) / np.array(d["aero"]["I14"]["omega"])
    rSP = np.array(d["spectral"]["W"]) / np.array(d["spectral"]["B"])
    out["I_scaling"] = dict(OF_W_over_B_door=float(rOF[1]), OF_median=float(np.median(rOF)),
                            spectral_door=float(rSP[1]), I_cubed=(0.18 / 0.14) ** 3,
                            OF_exponent_door=float(np.log(rOF[1]) / np.log(0.18 / 0.14)))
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
    pct = lambda a: [float(np.percentile(a, q)) for q in (5, 50, 95)]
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


if __name__ == "__main__":
    a, z, d = aero()
    jo, J, keys, rho = joint()
    json.dump(dict(aero=a, joint=jo), open(OUTJ, "w"), indent=1)
    print(json.dumps(dict(aero={k: v for k, v in a.items() if k != "per_class"},
                          per_class={k: {kk: vv for kk, vv in v.items() if kk != "ratio"}
                                     for k, v in a["per_class"].items()}, joint=jo), indent=1))
