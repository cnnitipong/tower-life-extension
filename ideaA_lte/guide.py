"""Practical guideline extraction: a 'risk-ladder' rule fitted to the optimised plans.

Rule RL(c_F, c_H, c_I, c_R) for a target P_T (per-detail no-action probability p0_i from the
RBI model, ratio r_i = p0_i / P_T):
    r >= c_F           inspect + Fe-SMA now, re-inspect at mid-term
    c_H <= r < c_F     inspect + HFMI now,   re-inspect
    c_I <= r < c_H     inspect now,          re-inspect
    c_R <= r < c_I     re-inspect only (nothing now)
    r < c_R            nothing
A variant ranks by the deterministic Miner sum at the end of the extension
D_i = (T_past + T_ext) * d_i (design S-N, no safety factors) instead of p0 (thresholds then
on D_i, independent of P_T, scaled by a single tightness factor s).

  python guide.py fit        fit the cut points on training instances, test on all others
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

from problem import OUT, Instance, fname
from mooce.pareto import nd_mask
from studies import rule_plans, cost_at

GOUT = os.path.join(OUT, "guide")
os.makedirs(GOUT, exist_ok=True)
TRAIN = ["A24u", "W24u", "A24L"]
TEST_MAIN = ["B24u"]
TARGETS = np.geomspace(0.0015, 0.1, 30)


def sens_names():
    import sens
    return [n for _, _, n in sens.scenarios()]


def reference(I, name):
    """Best-known exact front: MILP fronts (+ no-reinsp) united with every rule-family plan."""
    As = [np.load(os.path.join(OUT, f"{fname(name)}_milp_bi.npz"))["A"]]
    fn = os.path.join(OUT, f"{fname(name)}_milp_bi_noreinsp.npz")
    if os.path.exists(fn):
        As.append(np.load(fn)["A"])
    As += list(rule_plans(I).values())
    A = np.unique(np.vstack(As), axis=0)
    F = I.F(A, "bi", "exact")
    m = nd_mask(F)
    o = np.argsort(F[m, 0])
    return A[m][o], F[m][o]


def ladder(score, cuts):
    cF, cH, cI, cR = cuts
    a = np.zeros(score.shape, int)
    a = np.where(score >= cR, 6, a)          # re-inspect only
    a = np.where(score >= cI, 7, a)          # inspect + re-inspect
    a = np.where(score >= cH, 9, a)          # insp + HFMI + re-inspect
    a = np.where(score >= cF, 11, a)         # insp + Fe-SMA + re-inspect
    return a


def rule_front(I, cuts, kind="p0"):
    if kind == "p0":
        p0 = I.s1[:, 0]
        A = np.array([ladder(p0 / t, cuts) for t in TARGETS])
    else:                                    # Miner sum, tightness factor s sweeps the front
        D = (I.t_past + I.P["T_ext"]) * I.dvec
        A = np.array([ladder(D * s, cuts) for s in np.geomspace(0.05, 50, 30)])
    A = np.unique(A, axis=0)
    return A, I.F(A, "bi", "exact")


def regret(F, Fref, pmax=0.05):
    lo = Fref[:, 1].min() * 1.2
    out = []
    for c, p in F:
        if lo <= p <= pmax:
            c0 = cost_at(Fref, p)
            if np.isfinite(c0) and c0 > 0:
                out.append(100 * (c - c0) / c0)
    return np.array(out)


def curve_regret(F, Fref, pmax=0.05):
    """Regret of the rule's own front (its cheapest plan for each P) at log-spaced P levels."""
    G = F[nd_mask(F)]
    lo = max(Fref[:, 1].min(), G[:, 1].min()) * 1.05
    lv = np.geomspace(lo, pmax, 25)
    return np.array([100 * (cost_at(G, p) - cost_at(Fref, p)) / cost_at(Fref, p) for p in lv])


def fit():
    cache = {}
    def get(name):
        if name not in cache:
            I = Instance(name)
            cache[name] = (I, reference(I, name)[1])
        return cache[name]
    grids = {
        "p0": [c for c in itertools.product((1.5, 2, 3, 4, 6, 10), (0.6, 1, 1.5, 2, 3, 1e9), (0.1, 0.2, 0.3, 0.5, 0.8),
                                            (0.01, 0.03, 0.05, 0.1, 0.2))
               if c[0] > c[2] and (c[1] >= c[0] or c[1] > c[2]) and c[2] > c[3]],
    }
    res = {}
    for kind, grid in grids.items():
        best = None
        rows = []
        for cuts in grid:
            sc = []
            for name in TRAIN:
                I, Fref = get(name)
                _, F = rule_front(I, cuts, kind)
                sc.append(np.median(curve_regret(F, Fref)))
            rows.append((float(np.mean(sc)), cuts, sc))
            if best is None or rows[-1][0] < best[0]:
                best = rows[-1]
        rows.sort(key=lambda r: r[0])
        print(kind, "best cuts", best[1], "train median regret per instance", np.round(best[2], 2), flush=True)
        for r in rows[:8]:
            print("   ", np.round(r[0], 2), r[1], np.round(r[2], 2))
        res[kind] = dict(cuts=list(best[1]), train=dict(zip(TRAIN, map(float, best[2]))),
                         top=[dict(score=r[0], cuts=list(r[1])) for r in rows[:15]])
    cuts = tuple(res["p0"]["cuts"])
    # test: every other instance and every sensitivity scenario; compare with the best rule family
    test = {}
    for name in TRAIN + TEST_MAIN + sens_names():
        I, Fref = get(name)
        _, F = rule_front(I, cuts, "p0")
        cr = curve_regret(F, Fref)
        fam = rule_plans(I)
        fr = {}
        for lab, AR in fam.items():
            G = I.F(AR, "bi", "exact")
            fr[lab] = float(np.median(curve_regret(G, Fref))) if (G[:, 1] <= 0.05).sum() >= 2 else np.inf
        bl = min(fr, key=fr.get)
        # robust single-target check: plan for P_T = 1 % with the rule, its true P and cost vs optimum
        A1 = ladder(I.s1[:, 0] / 0.01, cuts)[None]
        f1 = I.F(A1, "bi", "exact")[0]
        test[name] = dict(median=float(np.median(cr)), p90=float(np.percentile(cr, 90)), max=float(cr.max()),
                          best_family=bl, best_family_median=fr[bl],
                          at1=dict(P=float(f1[1]), cost=float(f1[0]), opt_cost_same_P=float(cost_at(Fref, f1[1]))))
        print(f"{name:22s} ladder regret median {test[name]['median']:5.1f} p90 {test[name]['p90']:5.1f} | best family "
              f"{fr[bl]:5.1f} ({bl}) | P_T=1%: P={f1[1]*100:.2f}% cost {f1[0]:.0f} vs opt {cost_at(Fref, f1[1]):.0f}",
              flush=True)
    res["test"] = test
    json.dump(res, open(os.path.join(GOUT, "ladder_fit.json"), "w"), indent=1)


def diag(cuts=(3, 1.5, 0.2, 0.05), names=None):
    """Where does the ladder lose? Regret by P band (relative and absolute), calibration of the
    achieved P against the target, and the same per-plan metric for the best fixed rule family."""
    out = {}
    names = names or TRAIN + TEST_MAIN + [n for n in sens_names() if n != "A24u|c_lp=0.12"]
    bands = ((0.02, 0.05), (0.005, 0.02), (0.0, 0.005))
    for name in names:
        I = Instance(name)
        _, Fref = reference(I, name)
        p0 = I.s1[:, 0]
        rows = []
        for t in TARGETS:
            a = ladder(p0 / t, cuts)
            f = I.F(a[None], "bi", "exact")[0]
            c0 = cost_at(Fref, f[1])
            rows.append((t, f[0], f[1], c0))
        rows = np.array(rows)
        r = dict(calib=[float(x) for x in rows[:, 2] / rows[:, 0]])
        for lo, hi in bands:
            m = (rows[:, 2] > lo) & (rows[:, 2] <= hi) & (rows[:, 2] >= Fref[:, 1].min() * 1.2)
            if m.any():
                rel = 100 * (rows[m, 1] - rows[m, 3]) / rows[m, 3]
                r[f"{lo:g}-{hi:g}"] = dict(rel_median=float(np.median(rel)), rel_max=float(rel.max()),
                                          abs_median=float(np.median(rows[m, 1] - rows[m, 3])),
                                          abs_max=float(np.max(rows[m, 1] - rows[m, 3])))
        G = I.F(rule_plans(I)["Fe-SMA top-k, inspect rest +re-insp"], "bi", "exact")
        s_fam = [100 * (g[0] - cost_at(Fref, g[1])) / cost_at(Fref, g[1]) for g in G if g[1] <= 0.05 and g[0] > 0]
        s_lad = [100 * (x[1] - x[3]) / x[3] for x in rows if x[2] <= 0.05 and x[1] > 0 and x[2] >= Fref[:, 1].min() * 1.2]
        r["per_plan_median"] = dict(ladder=float(np.median(s_lad)), family=float(np.median(s_fam)))
        out[name] = r
        cal = rows[:, 2] / rows[:, 0]
        sel = (rows[:, 0] >= 0.003) & (rows[:, 0] <= 0.05)
        print(f"{name:22s} per-plan median: ladder {r['per_plan_median']['ladder']:5.1f} %, family "
              f"{r['per_plan_median']['family']:5.1f} % | P/target {cal[sel].min():.2f}-{cal[sel].max():.2f} | "
              + " | ".join(f"{k}: {v['rel_median']:.1f}% ({v['abs_median']:.1f} kEUR, max {v['abs_max']:.1f})"
                           for k, v in r.items() if "-" in k), flush=True)
    json.dump(out, open(os.path.join(GOUT, "ladder_diag.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    {"fit": fit, "diag": diag}[sys.argv[1]]()
