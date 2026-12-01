"""Engineering studies (bi-objective form: total cost incl. lost production vs risk).

  python studies.py fidelity            R2 / R1 vs exact P_sys (A8 enumeration sample, random
                                        and front plans of the 24-detail instances)
  python studies.py r1r2 <inst>         plans optimised with the first-order (independent)
                                        risk R1 vs the quadratic R2, both judged by exact P_sys
  python studies.py rules <inst>        conventional rule families vs the optimised front
  python studies.py mc <inst>           Monte Carlo check of exact P_sys on front plans
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import rbi
from exact import MILP
from problem import OUT, Instance
from mooce.pareto import nd_mask

SOUT = os.path.join(OUT, "studies")
os.makedirs(SOUT, exist_ok=True)


def ref_true_front(I):
    """Best-known (total cost, exact P_sys) front: exact enumeration (A8) or the union of
    the MILP R2 front, the MILP R1 front and every benchmark plan, re-evaluated exactly."""
    if I.name == "A8":
        d = np.load(os.path.join(OUT, "A8_exact.npz"))
        return d["A_true"], d["F_true"]
    As = [np.load(os.path.join(OUT, f"{I.name}_milp_bi.npz"))["A"]]
    fn = os.path.join(SOUT, f"{I.name}_r1r2.npz")
    if os.path.exists(fn):
        As.append(np.load(fn)["A_R1"])
    bdir = os.path.join(OUT, "bench")
    for f in os.listdir(bdir):
        if f.startswith(I.name + "_bi_") and f.endswith(".npz"):
            As.append(np.load(os.path.join(bdir, f))["A"])
    A = np.unique(np.vstack(As), axis=0)
    F = I.F(A, "bi", "exact")
    m = nd_mask(F)
    return A[m], F[m]


def cost_at(front_F, p):
    """Cheapest cost on a (cost, P) front achieving P <= p (inf if none)."""
    ok = front_F[:, 1] <= p * (1 + 1e-9)
    return front_F[ok, 0].min() if ok.any() else np.inf


# ------------------------------------------------------------------ fidelity
def fidelity(*names):
    out = {}
    d = np.load(os.path.join(OUT, "A8_exact.npz"))
    P, R2, R1 = d["fid_P"], d["fid_R2"], d["fid_R1"]
    out["A8_sample"] = summarize(P, R2, R1)
    for name in (names or ("A24", "W24", "B24")):
        I = Instance(name)
        rng = np.random.default_rng(0)
        A = rng.integers(0, I.K, (4000, I.nd))
        # biased sample towards low-risk plans as well
        A2 = np.where(rng.random((4000, I.nd)) < 0.7, rng.choice([3, 5] + ([9, 11] if I.K >= 12 else []), (4000, I.nd)), A)
        A = np.vstack([A, A2])
        P = rbi.psys_exact(I.tab, A)
        R2 = I.F_fast(A, "bi")[:, 1]
        R1 = I.s1[np.arange(I.nd), A].sum(1)
        out[name + "_random"] = summarize(P, R2, R1)
        fn = os.path.join(OUT, f"{name}_milp_bi.npz")
        if os.path.exists(fn):
            dm = np.load(fn)
            Af = dm["A"]
            out[name + "_front"] = summarize(rbi.psys_exact(I.tab, Af), dm["F"][:, 1],
                                             I.s1[np.arange(I.nd), Af].sum(1))
    json.dump(out, open(os.path.join(SOUT, "fidelity" + ("_" + "_".join(names) if names else "") + ".json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def summarize(P, R2, R1):
    from scipy.stats import spearmanr
    res = {"n": int(len(P))}
    for lab, R in (("R2", R2), ("R1", R1)):
        e = (R - P) / P
        res[lab] = dict(spearman=float(spearmanr(R, P)[0]))
        for lo, hi in ((0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 1.0)):
            m = (P >= lo) & (P < hi)
            if m.sum():
                res[lab][f"P[{lo},{hi})"] = dict(n=int(m.sum()), mean_rel_err=float(e[m].mean()),
                                                 max_abs_rel_err=float(np.abs(e[m]).max()))
    return res


# ------------------------------------------------------------------ R1 vs R2
def r1r2(name, n_eps=60):
    I = Instance(name)
    t = time.time()
    if name == "A8":
        nd = I.nd
        ids = np.arange(6 ** nd)
        A = np.stack(np.unravel_index(ids, (6,) * nd), 1)
        F1 = np.column_stack([I.F_fast(A, "bi")[:, 0], I.s1[np.arange(nd), A].sum(1)])
        A_R1 = A[nd_mask(F1)]
        A_R2 = np.load(os.path.join(OUT, "A8_exact.npz"))["A_bi"]
    else:
        M = MILP(I)
        M.obj["risk1"] = np.r_[I.m_risk1.h, np.zeros(M.nw)]
        x0, _ = M.solve({"total": 1.0, "risk1": 1e-3})
        xr, _ = M.solve({"risk1": 1.0})
        r_hi, r_lo = I.m_risk1.energy(x0[None])[0], I.m_risk1.energy(xr[None])[0]
        X = [x0, xr]
        for e in np.geomspace(r_lo * 1.0005, r_hi, n_eps):
            x1, _ = M.solve({"total": 1.0}, eps={"risk1": e})
            if x1 is None:
                continue
            c1 = I.m_total.energy(x1[None])[0]
            x2, _ = M.solve({"risk1": 1.0}, eps={"total": c1 + 1e-6})
            X.append(x2 if x2 is not None else x1)
        A = I.plans(np.array(X))
        F1 = I.F(A, "bi", "R1")
        A_R1 = A[nd_mask(F1)]
        A_R2 = np.load(os.path.join(OUT, f"{name}_milp_bi.npz"))["A"]
    FR1 = I.F(A_R1, "bi", "exact")
    FR2 = I.F(A_R2, "bi", "exact")
    np.savez(os.path.join(SOUT, f"{name}_r1r2.npz"), A_R1=A_R1, A_R2=A_R2, F_R1=FR1, F_R2=FR2)
    # compare: for each P level, cost of the cheapest plan from each family
    levels = np.geomspace(max(FR2[:, 1].min(), FR1[:, 1].min()) * 1.05, 0.1, 25)
    rows = []
    for p in levels:
        c1, c2 = cost_at(FR1, p), cost_at(FR2, p)
        rows.append(dict(P=float(p), cost_R1=float(c1), cost_R2=float(c2),
                         saving_R2_pct=float(100 * (c1 - c2) / c1) if np.isfinite(c1) and c1 > 0 else None))
    json.dump(dict(rows=rows, n_R1=len(A_R1), n_R2=len(A_R2), time=time.time() - t),
              open(os.path.join(SOUT, f"{name}_r1r2.json"), "w"), indent=1)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# ------------------------------------------------------------------ rules
def rule_plans(I):
    p0 = I.s1[:, 0]
    order = np.argsort(-p0)
    fam = {}
    for lab, top, rest in (("inspect top-k", 1, 0), ("insp+HFMI top-k", 3, 0), ("insp+Fe-SMA top-k", 5, 0),
                           ("Fe-SMA top-k, inspect rest", 5, 1), ("Fe-SMA top-k, HFMI rest", 5, 3),
                           ("HFMI top-k, inspect rest", 3, 1)):
        P = []
        for k in range(I.nd + 1):
            a = np.full(I.nd, rest)
            a[order[:k]] = top
            P.append(a)
        fam[lab] = np.array(P)
    if I.K >= 12:
        # re-inspection variants of the rule families (+6 r = same action plus mid-term
        # re-inspection at the r-th offered time; one label per time if several are offered)
        base = list(fam)
        for r, T in enumerate(I.T1s, start=1):
            suf = " +re-insp" if len(I.T1s) == 1 else f" +re-insp {T:g}yr"
            for lab in base:
                fam[lab + suf] = np.where(fam[lab] > 0, fam[lab] + 6 * r, 0)
        # ("inspect all now and at mid-term, Fe-SMA top-k" equals "Fe-SMA top-k, inspect rest +re-insp")
    # zone rule: everything in the lower section gets inspection + HFMI, the rest inspection
    lower = np.array([d["sec"] == 1 for d in I.dets])
    fam["zone: insp+HFMI sec1, inspect rest"] = np.where(lower, 3, 1)[None]
    fam["zone: insp+Fe-SMA sec1, inspect rest"] = np.where(lower, 5, 1)[None]
    return fam


def rules(name):
    I = Instance(name)
    Aref, Fref = ref_true_front(I)
    out = {}
    for lab, A in rule_plans(I).items():
        F = I.F(A, "bi", "exact")
        rows = []
        for a, f in zip(A, F):
            copt = cost_at(Fref, f[1])
            rows.append(dict(cost=float(f[0]), P=float(f[1]), opt_cost=float(copt),
                             saving_pct=float(100 * (f[0] - copt) / f[0]) if f[0] > 0 else 0.0))
        out[lab] = rows
        good = [r for r in rows if r["P"] <= 0.05 and r["cost"] > 0]
        if good:
            s = [r["saving_pct"] for r in good]
            print(f"{lab:38s} n={len(good):2d} saving at equal P (P<=5%): median {np.median(s):5.1f}% "
                  f"range {min(s):5.1f}-{max(s):5.1f}%")
    json.dump(dict(rules=out, ref=Fref.tolist()), open(os.path.join(SOUT, f"{name}_rules.json"), "w"))


def reinsp(name):
    """Value of the mid-term re-inspection option: exact fronts with and without it."""
    I = Instance(name)
    Fa = I.F(np.load(os.path.join(OUT, f"{name}_milp_bi.npz"))["A"], "bi", "exact")
    Fn = I.F(np.load(os.path.join(OUT, f"{name}_milp_bi_noreinsp.npz"))["A"], "bi", "exact")
    Fa, Fn = Fa[nd_mask(Fa)], Fn[nd_mask(Fn)]
    levels = np.geomspace(max(Fa[:, 1].min(), Fn[:, 1].min()) * 1.05, 0.1, 30)
    rows = []
    for p in levels:
        cn, ca = cost_at(Fn, p), cost_at(Fa, p)
        rows.append(dict(P=float(p), cost_no_reinsp=float(cn), cost_with=float(ca),
                         saving_pct=float(100 * (cn - ca) / cn) if np.isfinite(cn) and cn > 0 else None))
    json.dump(dict(rows=rows, Pmin_no=float(Fn[:, 1].min()), Pmin_with=float(Fa[:, 1].min())),
              open(os.path.join(SOUT, f"{name}_reinsp.json"), "w"), indent=1)
    print(name, "min achievable P: without", Fn[:, 1].min(), "with", Fa[:, 1].min())
    for r in rows[::3]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def uls(name, name_off="A24n"):
    """Cost of ignoring ULS: plans optimised without ULS, judged with ULS (exact P_sys)."""
    I = Instance(name)
    A_on = np.load(os.path.join(OUT, f"{name}_milp_bi.npz"))["A"]
    A_off = np.load(os.path.join(OUT, f"{name_off}_milp_bi.npz"))["A"]
    F_on, F_off = I.F(A_on, "bi", "exact"), I.F(A_off, "bi", "exact")
    Ioff = Instance(name_off)
    P_off_model = Ioff.F(A_on, "bi", "exact")[:, 1]          # same plans, ULS ignored
    share = 1 - P_off_model / F_on[:, 1]
    levels = np.geomspace(F_on[:, 1].min() * 1.05, 0.1, 30)
    rows = []
    for p in levels:
        c_off, c_on = cost_at(F_off, p), cost_at(F_on, p)
        rows.append(dict(P=float(p), cost_uls_ignored=float(c_off), cost_uls_aware=float(c_on),
                         saving_pct=float(100 * (c_off - c_on) / c_off) if np.isfinite(c_off) and c_off > 0 else None))
    # risk under-estimate if ULS is ignored: plans of the no-ULS front, P in both models
    under = Ioff.F(A_off, "bi", "exact")[:, 1] / F_off[:, 1]
    out = dict(rows=rows, uls_share_on_front=dict(median=float(np.median(share)), max=float(share.max())),
               ratio_P_noULS_over_P_true=dict(median=float(np.median(under)), min=float(under.min())))
    json.dump(out, open(os.path.join(SOUT, f"{name}_uls.json"), "w"), indent=1)
    print(name, "ULS share of P_sys on the front: median", round(np.median(share), 4), "max", round(share.max(), 4))
    print("   P(no-ULS model)/P(true) for no-ULS-optimised plans: median", round(np.median(under), 3), "min",
          round(under.min(), 3))
    for r in rows[::3]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def mc(name, N=4_000_000):
    I = Instance(name)
    Aref, Fref = ref_true_front(I)
    sel = np.unique(np.linspace(0, len(Aref) - 1, 8).astype(int))
    ex = rbi.psys_exact(I.tab, Aref[sel])
    if I.K >= 12:
        import rbi2
        est, ns = rbi2.mc_check(I.dvec, I.t_mm, I.dets, I.psi, Aref[sel], P=I.tab["P"], N=N, seed=7)
    else:
        est, ns = rbi.mc_check((I.dvec, I.t_mm, I.psi), Aref[sel], N=N, seed=7, P=I.P)
    # note: the MC conditions on survival of the instance's details only (A8: 8 details)
    out = [dict(exact=float(a), mc=float(b), se=float(np.sqrt(b * (1 - b) / ns))) for a, b in zip(ex, est)]
    json.dump(dict(rows=out, n_surv=int(ns)), open(os.path.join(SOUT, f"{name}_mc.json"), "w"), indent=1)
    for r in out:
        print(r)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fidelity":
        fidelity(*sys.argv[2:])
    else:
        {"r1r2": r1r2, "rules": rules, "mc": mc, "reinsp": reinsp, "uls": uls}[cmd](*sys.argv[2:])
