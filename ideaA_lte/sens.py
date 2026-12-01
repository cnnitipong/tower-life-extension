"""One-at-a-time cost / POD / effectiveness sensitivity on A24u.

  python sens.py tables          build the probability tables of every scenario (sequential)
  python sens.py jobs            print the MILP job list (one per line) for xargs
  python sens.py analyze         metrics, JSON and figure

Per scenario: exact eps-constraint MILP fronts (40 levels) with and without the re-inspection
option, evaluated in exact P_sys. Metrics
  cost_at   optimised total cost at P_sys = 0.5, 1, 2, 5 %
  rule      saving vs the best rule family (median over P <= 5 %)
  reinsp    saving of the re-inspection option (median over the common P range up to 10 %)
  plan      option mix of the optimised plan at P ~ 1 %
  regret    extra cost at equal P of using the NOMINAL front plans when the scenario is true
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from problem import OUT, Instance, fname
from mooce.pareto import nd_mask
from studies import rule_plans, cost_at

BASE = "A24u"
N_EPS = 40
LEVELS = {  # parameter: (low, high, nominal, label)
    "c_insp": (0.5, 2.0, 1.0, "inspection cost ×"),
    "c_hfmi": (0.5, 2.0, 1.0, "HFMI cost ×"),
    "c_fes": (0.5, 2.0, 1.0, "Fe-SMA cost ×"),
    "c_int": (0.5, 2.0, 1.0, "internal access cost ×"),
    "c_ext": (0.5, 2.0, 1.0, "rope-access cost ×"),
    "c_reinsp": (0.5, 1.2, 0.8, "mid-term insp. cost factor"),
    "c_lp": (0.06, 0.24, 0.12, "lost production kEUR/h"),
    "pod_x0": (0.4, 1.6, 0.8, "POD a50 [mm]"),
    "pod_b": (1.0, 2.5, 1.5, "POD slope"),
    "pod2_x0_patch": (0.8, 2.4, 1.2, "POD a50 through patch [mm]"),
    "r_H": (0.60, 0.85, 0.70, "HFMI stress factor"),
    "r_F": (0.45, 0.75, 0.60, "Fe-SMA stress factor"),
    "p_db": (0.01, 0.15, 0.05, "Fe-SMA debond prob."),
    "T1": (5.0, 10.0, 7.5, "re-inspection time [yr]"),
}
P_TARGETS = (0.005, 0.01, 0.02, 0.05)
SOUT = os.path.join(OUT, "sens")
os.makedirs(SOUT, exist_ok=True)


def scenarios():
    out = [("nominal", None, f"{BASE}|c_lp=0.12")]       # same model, separate file (40 eps)
    for k, (lo, hi, _, _) in LEVELS.items():
        for tag, v in (("lo", lo), ("hi", hi)):
            out.append((f"{k}_{tag}", k, f"{BASE}|{k}={v:g}"))
    return out


def front(I, name, tag=""):
    fn = os.path.join(OUT, f"{fname(name)}_milp_bi{tag}.npz")
    A = np.load(fn)["A"]
    F = I.F(A, "bi", "exact")
    m = nd_mask(F)
    o = np.argsort(F[m, 0])
    return A[m][o], F[m][o]


def best_known(I, *As):
    """Non-dominated set (total cost, exact P) of the union of plan sets."""
    A = np.unique(np.vstack(As), axis=0)
    F = I.F(A, "bi", "exact")
    m = nd_mask(F)
    o = np.argsort(F[m, 0])
    return A[m][o], F[m][o]


def mix(I, a):
    b, r = a % 6, a // 6
    return dict(none=int(((b == 0) & (r == 0)).sum()), inspect=int(np.isin(b, (1, 3, 5)).sum()),
                HFMI=int(np.isin(b, (2, 3)).sum()), FeSMA=int(np.isin(b, (4, 5)).sum()), reinsp=int(r.sum()),
                reinsp_only=int(((b == 0) & (r == 1)).sum()))


def analyze():
    res = {}
    nom_name = scenarios()[0][2]
    A_nom = front(Instance(nom_name), nom_name)[0]
    for key, par, name in scenarios():
        I = Instance(name)
        fam = rule_plans(I)
        AR = np.vstack(list(fam.values()))
        AR0 = np.vstack([v for k, v in fam.items() if "re-insp" not in k])
        Am, _ = front(I, name)
        An, _ = front(I, name, "_noreinsp")
        # best-known exact fronts: MILP fronts + rule plans + nominal plans (no-reinsp: without
        # any re-inspection option)
        A, F = best_known(I, Am, An, AR, A_nom)
        _, Fn = best_known(I, An, AR0, A_nom[(A_nom < 6).all(1)] if (A_nom < 6).all(1).any() else An)
        r_milp_only = float(np.mean([cost_at(front(I, name)[1], p) > cost_at(F, p) * 1.001 for p in P_TARGETS]))
        r = dict(param=par, name=name)
        r["cost_at"] = {f"{p:g}": float(cost_at(F, p)) for p in P_TARGETS}
        r["Pmin"] = float(F[:, 1].min())
        r["frac_targets_milp_beaten"] = r_milp_only     # share of P targets where the union beats the MILP front
        # best rule family
        best = None
        for lab, AR in fam.items():
            G = I.F(AR, "bi", "exact")
            s = [100 * (g[0] - cost_at(F, g[1])) / g[0] for g in G if g[1] <= 0.05 and g[0] > 0]
            if len(s) >= 3 and (best is None or np.median(s) < best[1]):
                best = (lab, float(np.median(s)), float(np.min(s)), float(np.max(s)))
        r["best_rule"] = dict(family=best[0], median=best[1], min=best[2], max=best[3])
        # value of re-inspection
        lv = np.geomspace(max(F[:, 1].min(), Fn[:, 1].min()) * 1.05, 0.1, 30)
        sv = [100 * (cost_at(Fn, p) - cost_at(F, p)) / cost_at(Fn, p) for p in lv]
        r["reinsp"] = dict(median=float(np.median(sv)), Pmin_no=float(Fn[:, 1].min()))
        # plan at 1 %
        k = np.argmin(np.abs(np.log(F[:, 1] / 0.01)))
        r["plan1"] = dict(P=float(F[k, 1]), cost=float(F[k, 0]), mix=mix(I, A[k]), A=A[k].tolist())
        res[key] = r
    # regret of the nominal plans
    for key, par, name in scenarios():
        I = Instance(name)
        fam = rule_plans(I)
        _, F = best_known(I, front(I, name)[0], front(I, name, "_noreinsp")[0], np.vstack(list(fam.values())), A_nom)
        G = I.F(A_nom, "bi", "exact")
        G = G[nd_mask(G)]
        lv = np.geomspace(max(F[:, 1].min(), G[:, 1].min()) * 1.05, 0.05, 25)
        rg = [100 * (cost_at(G, p) - cost_at(F, p)) / cost_at(F, p) for p in lv]
        res[key]["regret"] = dict(median=float(np.median(rg)), max=float(np.max(rg)),
                                  at1=float(100 * (cost_at(G, 0.01) - cost_at(F, 0.01)) / cost_at(F, 0.01)))
    json.dump(res, open(os.path.join(SOUT, "sens_A24u.json"), "w"), indent=1)
    nom = res["nominal"]
    print(f"{'scenario':18s} {'C@0.5%':>7s} {'C@1%':>6s} {'C@2%':>6s} {'C@5%':>6s} {'rule%':>6s} {'reins%':>6s} "
          f"{'regr%':>6s} {'rg@1%':>6s}  plan@1% (insp/HFMI/FeSMA/reinsp/reinsp-only)  best family")
    for key, r in res.items():
        c = r["cost_at"]; m = r["plan1"]["mix"]
        print(f"{key:18s} {c['0.005']:7.1f} {c['0.01']:6.1f} {c['0.02']:6.1f} {c['0.05']:6.1f} "
              f"{r['best_rule']['median']:6.1f} {r['reinsp']['median']:6.1f} {r['regret']['median']:6.1f} "
              f"{r['regret']['at1']:6.1f}  {m['inspect']:2d}/{m['HFMI']:2d}/{m['FeSMA']:2d}/{m['reinsp']:2d}/"
              f"{m['reinsp_only']:2d}  {r['best_rule']['family']}")
    figure(res)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
    nom = res["nominal"]
    c0 = nom["cost_at"]["0.01"]
    rows = []
    for k, (lo, hi, nv, lab) in LEVELS.items():
        cl, ch = res[f"{k}_lo"]["cost_at"]["0.01"], res[f"{k}_hi"]["cost_at"]["0.01"]
        rows.append((k, lab, lo, hi, 100 * (cl / c0 - 1), 100 * (ch / c0 - 1),
                     res[f"{k}_lo"]["regret"]["at1"], res[f"{k}_hi"]["regret"]["at1"],
                     res[f"{k}_lo"]["best_rule"]["median"], res[f"{k}_hi"]["best_rule"]["median"],
                     res[f"{k}_lo"]["reinsp"]["median"], res[f"{k}_hi"]["reinsp"]["median"]))
    rows.sort(key=lambda r: max(abs(r[4]), abs(r[5])))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 3.6), sharey=True)
    names = [f"{r[1]} ({r[2]:g} / {r[3]:g})" for r in rows]
    panels = ((4, 5, "(a) optimised cost at\nP=1 %, change [%]", 0.0),
              (6, 7, "(b) regret of nominal\nplan at P=1 % [%]", 0.0),
              (8, 9, "(c) saving vs best\nrule [%]", nom["best_rule"]["median"]),
              (10, 11, "(d) value of\nre-inspection [%]", nom["reinsp"]["median"]))
    for j, (il, ih, title, ref) in enumerate(panels):
        a = ax[j]
        lo = np.array([r[il] for r in rows]); hi = np.array([r[ih] for r in rows])
        a.barh(y - 0.19, lo - ref, left=ref, height=0.38, color="0.78", edgecolor="k", lw=0.4, label="low value")
        a.barh(y + 0.19, hi - ref, left=ref, height=0.38, color="0.25", edgecolor="k", lw=0.4, label="high value")
        a.axvline(ref, color="k", lw=0.6)
        a.set_title(title, fontsize=7)
        a.tick_params(axis="x", labelsize=6.5)
    ax[0].set_yticks(y); ax[0].set_yticklabels(names, fontsize=6.5)
    ax[0].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(OUT, "figs", "sens_A24u.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "figs", "sens_A24u.pdf"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tables":
        for key, par, name in scenarios():
            I = Instance(name)
            print(key, "P(none)", round(float(I.F(np.zeros((1, I.nd), int), "bi", "exact")[0, 1]), 5), flush=True)
    elif cmd == "jobs":
        for tag in ("", " noreinsp"):
            for key, par, name in scenarios():
                print(f"{name}{tag}")
    elif cmd == "analyze":
        analyze()
