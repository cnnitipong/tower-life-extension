"""v3 study: the mid-term re-inspection time is a decision (5, 7.5 or 10 yr into the
15-yr extension, chosen per detail; one internal-access campaign per section and time).

  python v3.py jobs        MILP job list (one per line) for xargs
  python v3.py analyze     metrics, JSON and figure

Option sets compared on the same instance (same costs, same probability tables):
  free     re-inspection at any of the three times (per detail)
  T5 / T7.5 / T10   re-inspection only at that time (= one common campaign time)
  none     no re-inspection
All fronts are exact eps-constraint MILP fronts in (total cost, R2) with the gap-filling
pass, re-evaluated in exact P_sys and united with the rule plans of the same option set
(best-known fronts). T7.5 and none reuse the v2 fronts of the reference instance
(identical option set and costs at 7.5 yr; checked table by table).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from problem import OUT, Instance, T1_MULTI
from mooce.pareto import nd_mask
from studies import rule_plans, cost_at

INSTS = {"A24t": "A24u", "W24t": "W24u", "B24t": "B24u", "A24Lt": "A24L"}
SETS = ("free", "T5", "T7.5", "T10", "none")
P_TARGETS = (0.005, 0.01, 0.02, 0.05)
VOUT = os.path.join(OUT, "v3")
os.makedirs(VOUT, exist_ok=True)


def jobs():
    for t in INSTS:
        print(t)
        print(f"{t} r=1")
        print(f"{t} r=3")
        if not os.path.exists(os.path.join(OUT, f"{INSTS[t]}_milp_bi_noreinsp.npz")):
            print(f"{t} noreinsp")


def _load(fn):
    return np.load(os.path.join(OUT, fn))["A"]


def plans_of(I, ref, s):
    """MILP front plans of option set s in the v3 encoding."""
    t = I.name
    if s == "free":
        return _load(f"{t}_milp_bi.npz")
    if s == "T5":
        return _load(f"{t}_milp_bi_r1.npz")
    if s == "T10":
        return _load(f"{t}_milp_bi_r3.npz")
    if s == "T7.5":
        A = _load(f"{ref}_milp_bi.npz")
        return np.where(A >= 6, A + 6, A)            # v2 r=1 (7.5 yr) -> v3 r=2
    fn = f"{ref}_milp_bi_noreinsp.npz"
    return _load(fn if os.path.exists(os.path.join(OUT, fn)) else f"{t}_milp_bi_noreinsp.npz")


def allowed(A, s):
    r = A // 6
    if s == "free":
        return np.ones(len(A), bool)
    if s == "none":
        return (r == 0).all(1)
    k = {"T5": 1, "T7.5": 2, "T10": 3}[s]
    return np.isin(r, (0, k)).all(1)


def best_known(I, A):
    A = np.unique(A, axis=0)
    F = I.F(A, "bi", "exact")
    m = nd_mask(F)
    o = np.argsort(F[m, 0])
    return A[m][o], F[m][o]


def campaigns(I, a):
    """Access campaigns used by plan a: list of (section, time)."""
    out = []
    for r, T in enumerate(I.T1s, start=1):
        for z in I.secs:
            if any(d["sec"] == z and x // 6 == r for d, x in zip(I.dets, a)):
                out.append((int(z), T))
    return out


def analyze():
    res = {}
    fronts = {}
    for t, ref in INSTS.items():
        I = Instance(t)
        fam = rule_plans(I)
        AR = np.vstack(list(fam.values()))
        allA = np.vstack([plans_of(I, ref, s) for s in SETS] + [AR])
        F_s, A_s = {}, {}
        for s in SETS:
            # best-known front of set s: every plan seen that is admissible in s
            A_s[s], F_s[s] = best_known(I, allA[allowed(allA, s)])
        fronts[t] = (I, A_s, F_s)
        r = dict(ref=ref, milp_beaten={})
        for s in SETS:
            Fm = I.F(plans_of(I, ref, s), "bi", "exact")
            Fm = Fm[nd_mask(Fm)]
            r["milp_beaten"][s] = float(np.mean([cost_at(Fm, p) > cost_at(F_s[s], p) * 1.001 for p in P_TARGETS]))
        r["cost_at"] = {s: {f"{p:g}": float(cost_at(F_s[s], p)) for p in P_TARGETS} for s in SETS}
        r["Pmin"] = {s: float(F_s[s][:, 1].min()) for s in SETS}
        # value of choosing the time (vs the best single common time at each target) and of
        # each fixed time, over a common P range
        lo = max(F_s[s][:, 1].min() for s in ("T5", "T7.5", "T10")) * 1.05
        lv = np.geomspace(lo, 0.1, 40)
        cf = np.array([cost_at(F_s["free"], p) for p in lv])
        cfix = {s: np.array([cost_at(F_s[s], p) for p in lv]) for s in ("T5", "T7.5", "T10")}
        cbest = np.min(np.vstack(list(cfix.values())), 0)
        argbest = np.array(("T5", "T7.5", "T10"))[np.argmin(np.vstack(list(cfix.values())), 0)]
        sv = 100 * (cbest - cf) / cbest
        r["choice_vs_best_fixed"] = dict(median=float(np.nanmedian(sv)), max=float(np.nanmax(sv)), min=float(np.nanmin(sv)),
                                         P_levels=lv.tolist(), saving=sv.tolist(), best_fixed=argbest.tolist())
        r["fixed_vs_free"] = {s: dict(median=float(np.nanmedian(100 * (cfix[s] - cf) / cfix[s])),
                                      max=float(np.nanmax(100 * (cfix[s] - cf) / cfix[s]))) for s in cfix}
        lv2 = np.geomspace(max(F_s["free"][:, 1].min(), F_s["none"][:, 1].min()) * 1.05, 0.1, 30)
        r["free_vs_none"] = float(np.nanmedian([100 * (cost_at(F_s["none"], p) - cost_at(F_s["free"], p))
                                             / cost_at(F_s["none"], p) for p in lv2]))
        r["T75_vs_none"] = float(np.nanmedian([100 * (cost_at(F_s["none"], p) - cost_at(F_s["T7.5"], p))
                                            / cost_at(F_s["none"], p) for p in lv2]))
        # timing structure along the free front
        A, F = A_s["free"], F_s["free"]
        rows = []
        for a, f in zip(A, F):
            rr = a // 6
            rows.append(dict(cost=float(f[0]), P=float(f[1]), n_by_time={f"{T:g}": int((rr == k).sum())
                                                                        for k, T in enumerate(I.T1s, 1)},
                             n_none=int((rr == 0).sum()), n_campaign_times=len({c[1] for c in campaigns(I, a)}),
                             campaigns=campaigns(I, a)))
        r["front_timing"] = rows
        k = int(np.argmin(np.abs(np.log(F[:, 1] / 0.01))))
        r["plan1"] = dict(rows[k], A=A[k].tolist())
        r["share_multi_time"] = float(np.mean([x["n_campaign_times"] >= 2 for x in rows if x["P"] <= 0.05]))
        res[t] = r
        c = r["cost_at"]
        print(f"\n{t} (ref {ref})  Pmin " + " ".join(f"{s}={r['Pmin'][s]:.4f}" for s in SETS))
        for p in P_TARGETS:
            print(f"   P={p:5.3f}  " + "  ".join(f"{s}={c[s][f'{p:g}']:7.1f}" for s in SETS))
        print(f"   choice vs best fixed: median {sv.size and np.nanmedian(sv):.1f} %  max {np.nanmax(sv):.1f} %")
        print("   fixed vs free (median %): " + ", ".join(f"{s} {v['median']:.1f}" for s, v in r["fixed_vs_free"].items()))
        print(f"   free vs none {r['free_vs_none']:.1f} %, T7.5 vs none {r['T75_vs_none']:.1f} %")
        print(f"   plan @1%: P={r['plan1']['P']:.4f} cost {r['plan1']['cost']:.1f} by time {r['plan1']['n_by_time']} "
              f"campaigns {r['plan1']['campaigns']}")
        print(f"   share of front plans (P<=5%) using >=2 campaign times: {r['share_multi_time']:.2f}")
        print("   MILP front beaten by union (share of targets): ", r["milp_beaten"])
    json.dump(res, open(os.path.join(VOUT, "v3_summary.json"), "w"), indent=1)
    figure(fronts, res)


def figure(fronts, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "hatch.linewidth": 0.5})
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1.0, 0.9]))
    I, A_s, F_s = fronts["A24t"]
    a = ax[0]
    sty = {"free": ("k", "-", 1.5, "time chosen per detail"), "T5": ("0.55", "--", 1.0, "all at 5 yr"),
           "T7.5": ("0.3", ":", 1.1, "all at 7.5 yr (v2)"), "T10": ("0.55", "-.", 1.0, "all at 10 yr"),
           "none": ("0.75", "-", 1.0, "no re-inspection")}
    for s in SETS:
        col, ls, lw, lab = sty[s]
        F = F_s[s]
        a.step(F[:, 0], F[:, 1], where="post", color=col, ls=ls, lw=lw, label=lab)
    a.set_yscale("log"); a.set_xlim(0, 250); a.set_ylim(1e-3, 0.2)
    a.set_xlabel("total cost [kEUR]"); a.set_ylabel("P(failure in 15-yr extension)")
    a.legend(frameon=False, fontsize=6); a.set_title("(a) A24: re-inspection time", fontsize=8)
    b = ax[1]
    mk = {"A24t": "o", "W24t": "s", "B24t": "^", "A24Lt": "D"}
    lab = {"A24t": "A24", "W24t": "W24", "B24t": "B24", "A24Lt": r"A24, $K_{mat}$=50"}
    for t, r in res.items():
        c = r["choice_vs_best_fixed"]
        b.plot(np.array(c["P_levels"]) * 100, c["saving"], marker=mk[t], ms=2.5, lw=0.7, color="0.2",
               mfc="white", label=lab[t])
    b.set_xscale("log"); b.axhline(0, color="k", lw=0.5)
    b.set_xlabel("target P [%]"); b.set_ylabel("saving vs best common time [%]")
    b.legend(frameon=False, fontsize=6); b.set_title("(b) value of choosing the time", fontsize=8)
    c = ax[2]
    A, F = A_s["free"], F_s["free"]
    k = int(np.argmin(np.abs(np.log(F[:, 1] / 0.01))))
    plan = A[k]
    p0 = I.s1[:, 0]
    z = np.arange(I.nd)
    short = [d["name"].replace("girth z=", "g ").replace("flange z=", "fl ").replace("door edge", "door") for d in I.dets]
    greys = ["1.0", "0.85", "0.65", "0.45", "0.25", "0.0"]
    hat = [None, "////", "xxxx", "...."]
    names = ["none", "inspect", "HFMI", "insp+HFMI", "Fe-SMA", "insp+Fe-SMA"]
    for i in range(I.nd):
        c.barh(z[i], p0[i] * 100, height=0.75, color=greys[plan[i] % 6], edgecolor="k", lw=0.4,
               hatch=hat[plan[i] // 6])
    for g, n in zip(greys, names):
        c.barh([-10], [0], color=g, edgecolor="k", lw=0.4, label=n)
    for r, T in enumerate(I.T1s, 1):
        c.barh([-10], [0], color="1.0", edgecolor="k", lw=0.4, hatch=hat[r], label=f"+ re-inspect {T:g} yr")
    c.set_ylim(-0.7, I.nd - 0.3); c.set_yticks(z); c.set_yticklabels(short, fontsize=4.5)
    c.set_xlabel("P_f, no action [%]"); c.set_ylabel("weld detail (bottom to top)")
    c.legend(frameon=False, fontsize=5.2, loc="upper right")
    c.set_title(f"(c) plan: P={F[k, 1] * 100:.2f}%, {F[k, 0]:.0f} kEUR", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figs", "v3_timing.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "figs", "v3_timing.pdf"))


if __name__ == "__main__":
    {"jobs": jobs, "analyze": analyze}[sys.argv[1]]()
