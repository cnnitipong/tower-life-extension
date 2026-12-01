"""Every number quoted in the manuscript, computed from the saved results.

Single-tower values are recomputed here against one best-known front per instance:
the union of the exact epsilon-constraint MILP fronts (with and without re-inspection,
gap-filled), every rule-family plan, every risk-ladder plan and every benchmark plan
(all methods, all seeds), re-evaluated with the exact system failure probability.
Sensitivity, POD, timing (v3), farm and benchmark values are read from the final
study files written by the ideaA_lte scripts.

  python paper_numbers.py          -> data/numbers.json, data/fig_data.npz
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
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))
sys.path.insert(0, ROOT)

from problem import OUT, Instance, fname, UNIT, LOST_PROD  # noqa: E402
from studies import rule_plans, cost_at  # noqa: E402
from guide import ladder  # noqa: E402
from mooce.pareto import nd_mask  # noqa: E402
import tower  # noqa: E402

DATA = os.path.join(PAPER, "data")
os.makedirs(DATA, exist_ok=True)
INSTS = ["A24u", "W24u", "B24u", "A24L"]
LABEL = {"A24u": "A", "W24u": "W", "B24u": "B", "A24L": "L"}
CUTS = (3, 1.5, 0.2, 0.05)
BEST_FAMILY = "Fe-SMA top-k, inspect rest +re-insp"


def nd_sorted(A, F):
    m = nd_mask(F)
    o = np.argsort(F[m, 0])
    return A[m][o], F[m][o]


def curve_regret(F, Fref, lo, hi=0.05, n=25):
    G = F[nd_mask(F)]
    lo = max(lo, G[:, 1].min() * 1.0001)
    lv = np.geomspace(lo, hi, n)
    c = np.array([cost_at(G, p) for p in lv]); c0 = np.array([cost_at(Fref, p) for p in lv])
    ok = np.isfinite(c) & np.isfinite(c0) & (c0 > 0)
    return lv[ok], 100 * (c[ok] - c0[ok]) / c0[ok]


def plan_regret(Fr, Fref, lo, hi=0.05):
    """Extra cost of each rule plan (P in [lo, hi], cost > 0) over the cheapest best-known
    plan that is at least as safe (a real plan, no interpolation)."""
    ok = (Fr[:, 1] >= lo) & (Fr[:, 1] <= hi) & (Fr[:, 0] > 0)
    c0 = np.array([cost_at(Fref, p) for p in Fr[ok, 1]])
    return Fr[ok, 1], 100 * (Fr[ok, 0] - c0) / c0


def plan_mix(I, a):
    b, r = a % 6, a // 6
    z = np.array([d["z"] for d in I.dets])
    act = (a > 0)
    return dict(none=int((a == 0).sum()), inspect_now=int(np.isin(b, (1, 3, 5)).sum()),
                hfmi=int(np.isin(b, (2, 3)).sum()), fesma=int(np.isin(b, (4, 5)).sum()),
                reinsp=int((r > 0).sum()), reinsp_only=int((a == 6).sum()),
                z_max_action=float(z[act].max()) if act.any() else 0.0)


def single(inst):
    I = Instance(inst)
    pool = [np.load(os.path.join(OUT, f"{fname(inst)}_milp_bi.npz"))["A"]]
    fn = os.path.join(OUT, f"{fname(inst)}_milp_bi_noreinsp.npz")
    if os.path.exists(fn):
        pool.append(np.load(fn)["A"])
    fam = rule_plans(I)
    pool += list(fam.values())
    p0 = I.s1[:, 0]
    T = np.geomspace(0.0015, 0.1, 40)
    lad = np.unique(np.array([ladder(p0 / t, CUTS) for t in T]), axis=0)
    pool.append(lad)
    bdir = os.path.join(OUT, "bench")
    nb = 0
    for f in os.listdir(bdir):
        if f.startswith(inst + "_bi_") and f.endswith(".npz"):
            pool.append(np.load(os.path.join(bdir, f))["A"]); nb += 1
    A = np.unique(np.vstack(pool), axis=0)
    F = I.F(A, "bi", "exact")
    AB, FB = nd_sorted(A, F)
    # optimiser-only front (MILP + benchmark runs), used to judge rule plans fairly
    opt = [pool[0]] + ([pool[1]] if os.path.exists(fn) else []) + pool[len(pool) - nb:]
    Ao = np.unique(np.vstack(opt), axis=0)
    _, FO = nd_sorted(Ao, I.F(Ao, "bi", "exact"))
    nr = (A < 6).all(1)
    AN, FN = nd_sorted(A[nr], F[nr])
    out = dict(n_pool=int(len(A)), n_front=int(len(AB)), opt_front_beaten_share=float(np.mean(
        [cost_at(FO, p) > cost_at(FB, p) * 1.001 for p in np.geomspace(FB[:, 1].min() * 1.05, 0.05, 30)])))
    A0 = np.zeros((1, I.nd), int)
    out["P_none"] = float(I.F(A0, "bi", "exact")[0, 1])
    out["Pmin"], out["Pmin_noreinsp"] = float(FB[:, 1].min()), float(FN[:, 1].min())
    out["cost_at"] = {f"{p:g}": float(cost_at(FB, p)) for p in (0.005, 0.01, 0.02, 0.05)}
    out["cost_at_noreinsp"] = {f"{p:g}": float(cost_at(FN, p)) for p in (0.005, 0.01, 0.02, 0.05)}
    hi = min(0.1, out["P_none"] * 0.9)
    lv = np.geomspace(max(FB[:, 1].min(), FN[:, 1].min()) * 1.05, hi, 30)
    sv = np.array([100 * (cost_at(FN, p) - cost_at(FB, p)) / cost_at(FN, p) for p in lv])
    sv = sv[np.isfinite(sv)]
    out["reinsp_saving"] = dict(median=float(np.median(sv)), min=float(sv.min()), max=float(sv.max())) if len(sv) else \
        dict(median=None, min=None, max=None)
    # risk concentration
    s = np.sort(p0)[::-1]
    out["top3_share"] = float(s[:3].sum() / s.sum())
    out["top8_share"] = float(s[:8].sum() / s.sum())
    order = np.argsort(-p0)
    out["top3_names"] = [I.dets[i]["name"] for i in order[:3]]
    out["n_p0_above_1e-3"] = int((p0 > 1e-3).sum())
    # rules and ladder: regret of each family's own front against the best-known front
    lo = FB[:, 1].min() * 1.2
    fams = {}
    for lab, Ar in fam.items():
        Fr = I.F(Ar, "bi", "exact")
        lvr, rg = plan_regret(Fr, FO, lo)
        if len(rg):
            fams[lab] = dict(median=float(np.median(rg)), min=float(rg.min()), max=float(rg.max()),
                             Pmin=float(Fr[:, 1].min()), cheapest_nonzero=float(Fr[Fr[:, 0] > 0, 0].min()))
    out["families"] = fams
    out["best_family"] = min(fams, key=lambda k: fams[k]["median"]) if fams else None
    FL = I.F(lad, "bi", "exact")
    lvl, rgl = plan_regret(FL, FO, lo)
    out["ladder"] = dict(median=float(np.median(rgl)), p90=float(np.percentile(rgl, 90)), max=float(rgl.max()),
                         n=int(len(rgl))) if len(rgl) else dict(median=None, p90=None, max=None, n=0)
    pr = (lvl >= 0.003) & (lvl <= 0.02)
    out["ladder"]["median_practical"] = float(np.median(rgl[pr])) if len(rgl) and pr.any() else None
    fb = I.F(fam[BEST_FAMILY], "bi", "exact"); pf, rf = plan_regret(fb, FO, lo)
    prf = (pf >= 0.003) & (pf <= 0.02)
    out["best_family_practical"] = dict(median=float(np.median(rf[prf])) if prf.any() else None,
                                        min=float(rf[prf].min()) if prf.any() else None,
                                        max=float(rf[prf].max()) if prf.any() else None)
    # ladder calibration: achieved P / target for targets 0.3-3 %
    Tc = np.geomspace(0.003, 0.03, 15)
    Pc = I.F(np.array([ladder(p0 / t, CUTS) for t in Tc]), "bi", "exact")[:, 1]
    out["ladder_P_over_target"] = dict(min=float((Pc / Tc).min()), max=float((Pc / Tc).max()))
    # plan at P <= 1 %
    k = int(np.argmin(np.where(FB[:, 1] <= 0.01, FB[:, 0], np.inf))) if FB[:, 1].min() <= 0.01 else int(np.argmin(FB[:, 1]))
    out["plan1"] = dict(cost=float(FB[k, 0]), P=float(FB[k, 1]), **plan_mix(I, AB[k]), A=AB[k].tolist())
    fd = dict(FO=FO, FB=FB, FN=FN, AB=AB, FL=FL[nd_mask(FL)], p0=p0, z=np.array([d["z"] for d in I.dets]),
              kind=np.array([d["kind"] for d in I.dets]))
    for lab in (BEST_FAMILY, "Fe-SMA top-k, inspect rest", "insp+Fe-SMA top-k", "inspect top-k +re-insp"):
        Fr = I.F(fam[lab], "bi", "exact"); fd["fam:" + lab] = Fr[nd_mask(Fr)]
    return out, fd


def model_facts():
    S = pickle.load(open(os.path.join(OUT, "tables_A_20.pkl"), "rb"))
    f = S["f_modal"]
    out = dict(f1=float(f[0]), f2=float(f[1]) if len(f) > 1 else None, kappa=float(S["kappa"]), psi=float(S["psi"]),
               sd_ln_life=float(S["cal"]["sd_ln_life"]), n_details=len(S["dets"]))
    dets = S["dets"]
    out["door_t_mm"] = float(dets[1]["t_mm"])
    dv = {}
    for site, tp in (("A", 20), ("W", 20), ("B", 25)):
        Sx = pickle.load(open(os.path.join(OUT, f"tables_{site}_{tp}.pkl"), "rb"))
        D = Sx["dvec"] * 20
        dv[site] = dict(D20_max=float(D.max()), D20_door=float(D[1]), D20_base=float(D[0]))
    out["D20"] = dv
    out["tip_check"] = None
    out["mass_t"] = None
    out["unit"] = dict(UNIT=UNIT, lost_prod=LOST_PROD)
    return out


def mc_and_fidelity():
    out = {}
    for inst in INSTS:
        fn = os.path.join(OUT, "studies", f"{inst}_mc.json")
        if os.path.exists(fn):
            d = json.load(open(fn))
            z = [abs(r["mc"] - r["exact"]) / r["se"] for r in d["rows"] if r["se"] > 0]
            rel = [abs(r["mc"] - r["exact"]) / r["exact"] for r in d["rows"] if r["exact"] > 0]
            out[inst] = dict(n_plans=len(d["rows"]), max_abs_z=float(max(z)), n_surv=int(d.get("n_surv", 0)),
                             Pmin=float(min(r["exact"] for r in d["rows"])),
                             Pmax=float(max(r["exact"] for r in d["rows"])), max_rel=float(max(rel)))
    fd = json.load(open(os.path.join(OUT, "studies", "fidelity_A24u_W24u_B24u_A24L.json")))
    fid = {}
    for k, v in fd.items():
        if not k.endswith("_front"):
            continue
        row = {}
        for form in ("R2", "R1"):
            b = v[form]
            row[form] = {kk: dict(n=b[kk]["n"], mean=b[kk]["mean_rel_err"], max=b[kk].get("max_abs_rel_err"))
                         for kk in b if kk.startswith("P[")}
            row[form]["spearman"] = b["spearman"]
        fid[k] = row
    return out, fid


def r1r2():
    out = {}
    for inst in INSTS:
        fn = os.path.join(OUT, "studies", f"{inst}_r1r2.json")
        if os.path.exists(fn):
            d = json.load(open(fn))
            s = [r["saving_R2_pct"] for r in d["rows"] if r.get("saving_R2_pct") is not None]
            out[inst] = dict(median=float(np.median(s)), min=float(min(s)), max=float(max(s)))
    return out


def uls():
    out = {}
    for inst in ("A24u", "A24L"):
        d = json.load(open(os.path.join(OUT, "studies", f"{inst}_uls.json")))
        s = [r["saving_pct"] for r in d["rows"] if r.get("saving_pct") is not None]
        out[inst] = dict(share_med=d["uls_share_on_front"]["median"], share_max=d["uls_share_on_front"]["max"],
                         under_med=d["ratio_P_noULS_over_P_true"]["median"],
                         under_min=d["ratio_P_noULS_over_P_true"]["min"],
                         decision_med=float(np.median(np.abs(s))))
    return out


def sensitivity():
    d = json.load(open(os.path.join(OUT, "sens", "sens_A24u.json")))
    nom = d["nominal"]["cost_at"]["0.01"]
    rows = {}
    for k, v in d.items():
        rows[k] = dict(param=v["param"], cost1=v["cost_at"]["0.01"], change1=100 * (v["cost_at"]["0.01"] - nom) / nom,
                       best_family=v["best_rule"]["family"], gain_med=v["best_rule"]["median"],
                       reinsp_med=v["reinsp"]["median"], regret_at1=v["regret"]["at1"],
                       regret_med=v["regret"]["median"], mix=v["plan1"]["mix"])
    sc = [r for k, r in rows.items() if k != "nominal"]
    out = dict(nominal_cost1=nom, rows=rows,
               reinsp_range=[min(r["reinsp_med"] for r in rows.values()), max(r["reinsp_med"] for r in rows.values())],
               gain_range=[min(r["gain_med"] for r in rows.values()), max(r["gain_med"] for r in rows.values())],
               same_family=all(r["best_family"] == BEST_FAMILY for r in rows.values()),
               n_scen=len(sc),
               cost_regret_max=max(r["regret_at1"] for k, r in rows.items() if k.startswith("c_")))
    return out


def scen_rules():
    """Ladder and best-family plan regret against the scenario's optimiser front (MILP with and
    without re-inspection), for every sensitivity scenario and the field-POD cases."""
    import sens
    names = [n for _, _, n in sens.scenarios()] + ["A24u|pod_x0=2", "A24u|pod_x0=3"]
    out = {}
    for name in names:
        fa = os.path.join(OUT, f"{fname(name)}_milp_bi.npz")
        if not os.path.exists(fa):
            continue
        I = Instance(name)
        As = [np.load(fa)["A"]]
        fb = os.path.join(OUT, f"{fname(name)}_milp_bi_noreinsp.npz")
        if os.path.exists(fb):
            As.append(np.load(fb)["A"])
        A = np.unique(np.vstack(As), axis=0)
        _, FO = nd_sorted(A, I.F(A, "bi", "exact"))
        lo = FO[:, 1].min() * 1.2
        p0 = I.s1[:, 0]
        T = np.geomspace(0.0015, 0.1, 40)
        FL = I.F(np.unique(np.array([ladder(p0 / t, CUTS) for t in T]), axis=0), "bi", "exact")
        pl, rl = plan_regret(FL, FO, lo)
        Fb = I.F(rule_plans(I)[BEST_FAMILY], "bi", "exact")
        pb, rb = plan_regret(Fb, FO, lo)
        sel = (pb >= 0.003) & (pb <= 0.02)
        Tc = np.geomspace(0.003, 0.03, 15)
        Pc = I.F(np.array([ladder(p0 / t, CUTS) for t in Tc]), "bi", "exact")[:, 1]
        out[name] = dict(ladder_med=float(np.median(rl)), ladder_p90=float(np.percentile(rl, 90)),
                         family_med=float(np.median(rb[sel])) if sel.any() else None,
                         kappa_max=float((Pc / Tc).max()), kappa_min=float((Pc / Tc).min()))
        print("  scen", name, {k: round(v, 2) if v is not None else None for k, v in out[name].items()}, flush=True)
    sc = {k: v for k, v in out.items() if "pod_x0=2" not in k and "pod_x0=3" not in k and k != "A24u|c_lp=0.12"}
    med = np.array([v["ladder_med"] for v in sc.values()])
    fam = np.array([v["family_med"] for v in sc.values() if v["family_med"] is not None])
    return dict(rows=out, n=len(sc), ladder_med_of_med=float(np.median(med)), ladder_min=float(med.min()),
                ladder_max=float(med.max()), family_min=float(fam.min()), family_max=float(fam.max()),
                family_med=float(np.median(fam)))


def ladder_scen():
    d = json.load(open(os.path.join(OUT, "guide", "ladder_interp.json")))
    sc = {k: v for k, v in d.items() if "|" in k}
    med = np.array([v["ladder_median"] for v in sc.values()])
    fam = np.array([v["family_median"] for v in sc.values()])
    return dict(n=len(sc), ladder_med_of_med=float(np.median(med)), ladder_min=float(med.min()),
                ladder_max=float(med.max()), family_min=float(fam.min()), family_max=float(fam.max()))


def pod_field():
    d = json.load(open(os.path.join(OUT, "guide", "pod_field.json")))
    out = {}
    for k, v in d.items():
        out[f"{v['x0']:g}"] = dict(c1=v["c0.01"], c1_none=v["cnone0.01"], Pmin=v["Pmin"],
                                   c05=v["c0.005"], c2=v["c0.02"])
    base = out["0.8"]["c1"]
    for k in out:
        out[k]["change1"] = 100 * (out[k]["c1"] - base) / base
    return out


def v3():
    d = json.load(open(os.path.join(OUT, "v3", "v3_summary.json")))
    out = {}
    for k, v in d.items():
        out[k] = dict(cost1={s: v["cost_at"][s]["0.01"] for s in v["cost_at"]},
                      fixed_vs_free={s: v["fixed_vs_free"][s]["median"] for s in v["fixed_vs_free"]},
                      choice_med=v["choice_vs_best_fixed"]["median"], choice_max=v["choice_vs_best_fixed"]["max"],
                      free_vs_none=v["free_vs_none"], share_multi=v["share_multi_time"])
    return out


def bench():
    out = {}
    d2 = json.load(open(os.path.join(OUT, "bench_summary_v2.json")))
    for k, v in d2.items():
        if not k.endswith("_bi"):
            continue
        out[k[:-3]] = {m: dict(HV=s["HV_med"], HVq=[s["HV_q25"], s["HV_q75"]], t=s["time_med"],
                               HVeng=s.get("HVeng_med"), p_vs_W=s.get("p_vs_W"))
                       for m, s in v["summary"].items()}
    d3 = json.load(open(os.path.join(OUT, "bench_summary_v3.json")))
    v = d3["A24t_bi"]
    out["A24t"] = {m: dict(HV=s["HV_med"], HVq=[s["HV_q25"], s["HV_q75"]], t=s["time_med"], HVeng=s.get("HVeng_med"),
                           p_vs_W=s.get("p_vs_W")) for m, s in v["summary"].items()}
    return out


def farm():
    out = {}
    for f in ("F30", "F12"):
        S = json.load(open(os.path.join(OUT, "farm", f"{f}_summary.json")))
        L = json.load(open(os.path.join(OUT, "farm", f"{f}_layout.json")))
        Pt = np.array(S["alloc_EN03"]["P_tower"]); Pu = np.array(S["alloc_uniform_EN03"]["P_tower"])
        low = np.array(S["alloc_EN03"]["low"]); m = np.array(S["alloc_EN03"]["mult"])
        out[f] = dict(n_towers=S["n_towers"], n_vars=S["n_vars"], n_classes=len(S["classes"]),
                      n_low=int(low.sum()), mult_min=float(m.min()), mult_max=float(m.max()),
                      ref_points=S["ref_points"], ref_share=S["ref_share_on_union"], ref_time=S["ref_time"],
                      EN_none=S["P_any_vs_EN"][0][0], Pany_none=S["P_any_vs_EN"][0][1],
                      opt_cost_at=S["opt_cost_at"],
                      baselines={k: dict(med=v["saving_med"], lo=v["saving_range"][0], hi=v["saving_range"][1],
                                         cost_at=v["cost_at"]) for k, v in S["baselines"].items()},
                      alloc=dict(cost=S["alloc_EN03"]["cost"], EN=S["alloc_EN03"]["EN"],
                                 ucost=S["alloc_uniform_EN03"]["cost"], uEN=S["alloc_uniform_EN03"]["EN"],
                                 Pt_min=float(Pt.min()), Pt_max=float(Pt.max()), Pu_min=float(Pu.min()),
                                 Pu_max=float(Pu.max()),
                                 Pt_lowwake=float(Pt[(m < 0.8) & ~low].mean()) if ((m < 0.8) & ~low).any() else None,
                                 Pt_highwake=float(Pt[(m > 0.95) & ~low].mean()), Pt_low_tough=float(Pt[low].mean())),
                      Pany_vs_EN=S["P_any_vs_EN"], mix=S["mix_EN03"],
                      solvers=S["solvers_qubo_space"])
        # P(any) at E[N] about 0.3 by log interpolation
        pa = np.array(S["P_any_vs_EN"]); o = np.argsort(pa[:, 0])
        out[f]["Pany_at_EN03"] = float(np.exp(np.interp(np.log(0.3), np.log(pa[o, 0]), np.log(pa[o, 1]))))
        out[f]["Pany_at_EN01"] = float(np.exp(np.interp(np.log(0.1), np.log(pa[o, 0]), np.log(pa[o, 1]))))
        P0 = np.array(L["wU_farm"])
    return out


def main():
    res = dict(model=model_facts())
    figd = {}
    res["single"] = {}
    for inst in INSTS:
        o, fd = single(inst)
        res["single"][inst] = o
        for k, v in fd.items():
            figd[f"{inst}:{k}"] = v
        print(inst, "cost@1%", round(o["cost_at"]["0.01"], 1), "noreinsp", round(o["cost_at_noreinsp"]["0.01"], 1),
              "reinsp", {k: round(v, 1) for k, v in o["reinsp_saving"].items()}, "best", o["best_family"],
              round(o["families"][o["best_family"]]["median"], 1), "ladder", round(o["ladder"]["median"], 2),
              "top3", round(o["top3_share"], 3), "plan1", {k: v for k, v in o["plan1"].items() if k != "A"}, flush=True)
    scf = "A24u|scf_door=1.88"
    if os.path.exists(os.path.join(OUT, f"{fname(scf)}_milp_bi_noreinsp.npz")):
        o, fd = single(scf)
        res["single_scf"] = o
        for k, v in fd.items():
            figd[f"SCF:{k}"] = v
        print("SCF", "cost@1%", round(o["cost_at"]["0.01"], 1), "reinsp", round(o["reinsp_saving"]["median"], 1),
              "fam", o["best_family_practical"], "ladder", round(o["ladder"]["median"], 2), "top3", round(o["top3_share"], 3),
              "plan1", {k: v for k, v in o["plan1"].items() if k != "A"}, flush=True)
    res["mc"], res["fidelity"] = mc_and_fidelity()
    res["r1r2"] = r1r2()
    res["uls"] = uls()
    res["sens"] = sensitivity()
    pass  # superseded by scen_rules (plan-based regret)
    res["scen_rules"] = scen_rules()
    res["pod"] = pod_field()
    res["v3"] = v3()
    res["bench"] = bench()
    res["farm"] = farm()
    json.dump(res, open(os.path.join(DATA, "numbers.json"), "w"), indent=1, default=lambda x: x.tolist()
              if hasattr(x, "tolist") else str(x))
    np.savez(os.path.join(DATA, "fig_data.npz"), **{k: np.asarray(v) for k, v in figd.items()})
    print("written", os.path.join(DATA, "numbers.json"))


if __name__ == "__main__":
    main()
