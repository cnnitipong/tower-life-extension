"""Numbers for the reviewer scenarios (door SCF, door azimuth, residual stress, HFMI depth,
re-inspection time, no Fe-SMA).  Same definitions as paper_numbers.single().

  python review_numbers.py   -> data/review_numbers.json
"""
import json, os, sys
import numpy as np
from paper_numbers import single, nd_sorted, plan_mix, OUT, DATA, Instance, fname, cost_at

SC = ["A24u|scf_door=1.88", "A24u|scf_door_fix=1.88", "A24u|scf_door_fix=2.93", "W24u|scf_door=1.88",
      "A24L|scf_door=1.88", "A24u|door_ang=290", "A24u|sig_res_aw=355|sig_res_hfmi=355",
      "A24L|sig_res_aw=355|sig_res_hfmi=355", "A24u|a_H=0.5|r_H=0.85", "A24u|T1=2.5", "A24u|T1=3.75"]
KEEP = ("P_none", "Pmin", "Pmin_noreinsp", "cost_at", "cost_at_noreinsp", "reinsp_saving", "top3_share",
        "top3_names", "ladder", "ladder_P_over_target", "plan1", "best_family", "best_family_practical")


def nofes():
    I = Instance("A24u")
    out = {}
    for tag in ("nofes", "nofes_noreinsp"):
        A = np.load(os.path.join(OUT, f"{fname('A24u')}_milp_bi_{tag}.npz"))["A"]
        AB, FB = nd_sorted(A, I.F(A, "bi", "exact"))
        k = int(np.argmin(np.where(FB[:, 1] <= 0.01, FB[:, 0], np.inf)))
        out[tag] = dict(Pmin=float(FB[:, 1].min()),
                        cost_at={f"{p:g}": float(cost_at(FB, p)) for p in (0.005, 0.01, 0.02, 0.05)},
                        plan1=dict(cost=float(FB[k, 0]), P=float(FB[k, 1]), **plan_mix(I, AB[k])))
        out[tag + "_F"] = FB
    lv = np.geomspace(max(out["nofes"]["Pmin"], out["nofes_noreinsp"]["Pmin"]) * 1.05, 0.1, 30)
    sv = np.array([100 * (cost_at(out["nofes_noreinsp_F"], p) - cost_at(out["nofes_F"], p)) / cost_at(out["nofes_noreinsp_F"], p) for p in lv])
    out["reinsp_saving"] = dict(median=float(np.median(sv)), min=float(sv.min()), max=float(sv.max()))
    for t in ("nofes_F", "nofes_noreinsp_F"):
        out.pop(t)
    return out


def main(only=None):
    fo = os.path.join(DATA, "review_numbers.json")
    res = json.load(open(fo)) if only else {}
    for s in (only or SC):
        o, _ = single(s)
        res[s] = {k: o[k] for k in KEEP if k in o}
        res[s]["plan1"].pop("A", None)
        print(s, "Pnone", round(100 * o["P_none"], 2), "c1", round(o["cost_at"]["0.01"], 1),
              "c1nr", round(o["cost_at_noreinsp"]["0.01"], 1), "reinsp", o["reinsp_saving"]["median"],
              "top3", round(o["top3_share"], 2), "plan1", {k: v for k, v in o["plan1"].items()}, flush=True)
    if not only:
        res["A24u|nofes"] = nofes()
        print("nofes", res["A24u|nofes"], flush=True)
    json.dump(res, open(fo, "w"), indent=1)


if __name__ == "__main__":
    # with arguments: only these scenarios, merged into the existing file (second review round:
    # "A24u|corr=2" "A24L|corr=2" "A24u|scf_door_fix=2.27" "A24u|scf_door=2.27" "A24u|scf_fe=1")
    main(sys.argv[1:] or None)
