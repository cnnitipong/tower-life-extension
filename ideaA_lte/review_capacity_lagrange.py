from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from farm import FOUT
from review_farm_decomp import Classes, TAGS, MOBV, _nd

COUT = os.path.join(os.path.dirname(FOUT), "capacity")
E_TARGET = 0.3


def add_hours(pts):
    for k, d in pts.items():
        I = d["I"]
        d["hours"] = I.h[np.arange(I.nd)[None, :], d["A"] % 6].sum(1)
    return pts


def knapsack(pts, n, e, cost, H_cap=None, allow=None):
    var, c, p, h = [], [], [], []
    for k, d in pts.items():
        idx = np.arange(len(d["A"])) if allow is None else np.flatnonzero(allow(d))
        if not len(idx):
            return None
        cc = cost[k][idx]
        keep = idx if H_cap is not None else idx[_nd(cc, d["P"][idx])]
        for j in keep:
            var.append((k, j)); c.append(cost[k][j]); p.append(d["P"][j]); h.append(d["hours"][j])
    c, p, h = np.array(c), np.array(p), np.array(h)
    ks = list(pts)
    Aeq = np.zeros((len(ks), len(var)))
    for v, (k, j) in enumerate(var):
        Aeq[ks.index(k), v] = 1
    beq = np.array([n[k] for k in ks], float)
    cons = [LinearConstraint(Aeq, beq, beq), LinearConstraint(p[None], -np.inf, e)]
    if H_cap is not None:
        cons.append(LinearConstraint(h[None], -np.inf, H_cap))
    res = milp(c + 1e-9 * p, constraints=cons, integrality=np.ones(len(var)),
               bounds=Bounds(0, np.array([n[k] for k, _ in var], float)),
               options=dict(time_limit=120, mip_rel_gap=1e-6))
    if res.x is None:
        return None
    x = np.round(res.x).astype(int)
    return dict(obj=float(c @ x), EN=float(p @ x), hours=float(h @ x),
                counts=[(var[v], int(x[v])) for v in range(len(var)) if x[v] > 0])


def farm_best(pts, n, e, lam=0.0, H_cap=None):
    best = None
    t0 = time.time()
    for T in TAGS:
        Tm = np.array(T)
        cost = {k: d["cost"] + lam * d["hours"] for k, d in pts.items()}
        r = knapsack(pts, n, e, cost, H_cap=H_cap, allow=lambda d: (d["need"] <= Tm).all(1))
        if r is None:
            continue
        need = np.zeros(3, int)
        for (k, j), m in r["counts"]:
            need |= pts[k]["need"][j]
        mob = float(need @ MOBV)
        true_cost = r["obj"] - lam * r["hours"] + mob
        priced = r["obj"] + mob
        if best is None or priced < best["priced"]:
            best = dict(cost=true_cost, priced=priced, EN=r["EN"], hours=r["hours"], counts=r["counts"], crews=list(T))
    if best is not None:
        print(f"lam={lam:.4f} cap={'yes' if H_cap else 'no'} cost={best['cost']:.1f} hours={best['hours']:.1f} ({time.time() - t0:.0f} s)", flush=True)
    else:
        print(f"lam={lam:.4f} cap={'yes' if H_cap else 'no'}: no feasible plan", flush=True)
    return best


LAMS = (0.25, 0.75, 2.0, 5.0)
N_EPS = 10
TAGS_GEN = ("", "_nofes")


def gen_class(args):
    farm, k = args
    from exact import MILP, forbidden
    import rbi
    Cl = Classes(farm)
    d = Cl.pts[k]; I = d["I"]
    M = MILP(I)
    h = np.zeros(M.N)
    for i in range(I.nd):
        for a in range(I.K):
            h[I.var(i, a)] = I.h[i, a % 6]
    M.obj["hours"] = h
    lo, hi = float(d["P"][d["P"] > 0].min()), float(d["P"].max())
    X = []
    t0 = time.time()
    for tag in TAGS_GEN:
        M.forbid = forbidden(I, tag)
        for lam in LAMS:
            for e in np.geomspace(lo * 1.05, hi, N_EPS):
                x, _ = M.solve({"total": 1.0, "hours": lam}, eps={"risk": e}, time_limit=120, gap=1e-4)
                if x is not None:
                    X.append(x)
    A = np.unique(I.plans(np.array(X)), axis=0)
    fn = os.path.join(COUT, f"{farm}_lagcand_{k}.npz")
    np.savez(fn, A=A)
    print(f"class {k}: {len(A)} new plans in {time.time() - t0:.0f} s", flush=True)
    return k


def generate(farm, workers=4):
    from multiprocessing import Pool
    Cl = Classes(farm)
    ks = [k for k in Cl.pts if not os.path.exists(os.path.join(COUT, f"{farm}_lagcand_{k}.npz"))]
    with Pool(workers) as p:
        list(p.imap_unordered(gen_class, [(farm, k) for k in ks]))


def add_generated(farm, pts):
    import rbi
    from review_farm_decomp import needs
    n_new = 0
    for k, d in pts.items():
        fn = os.path.join(COUT, f"{farm}_lagcand_{k}.npz")
        if not os.path.exists(fn):
            continue
        A = np.unique(np.vstack([d["A"], np.load(fn)["A"]]), axis=0)
        n_new += len(A) - len(d["A"])
        I = d["I"]
        d.update(A=A, cost=I.F(A, "bi")[:, 0], P=rbi.psys_exact(I.tab, A), need=needs(A))
    return n_new


def run(farm, extra=False):
    S = json.load(open(os.path.join(COUT, f"{farm}_setup.json")))
    H_cap = S["H_cap"]
    t0 = time.time()
    Cl = Classes(farm)
    pts, n = Cl.pts, Cl.n
    n_new = add_generated(farm, pts) if extra else 0
    pts = add_hours(pts)
    t_load = time.time() - t0
    print(f"loaded {sum(len(d['A']) for d in pts.values())} candidates ({n_new} hour-priced) in {t_load:.0f} s", flush=True)
    if min_hours(pts, n) > H_cap:
        print('infeasible: candidate set cannot meet the cap', flush=True)

    t1 = time.time()
    base = farm_best(pts, n, E_TARGET)
    trace = [dict(lam=0.0, cost=base["cost"], hours=base["hours"], bound=base["priced"])]
    lo, hi = 0.0, 0.05
    while hi < 1e4:
        r = farm_best(pts, n, E_TARGET, hi)
        trace.append(dict(lam=hi, cost=r["cost"], hours=r["hours"], bound=r["priced"] - hi * H_cap))
        if r["hours"] <= H_cap + 1e-9:
            feas = r
            break
        lo, hi = hi, 2 * hi
    else:
        feas = None
    for _ in range(25 if feas else 0):
        mid = 0.5 * (lo + hi)
        r = farm_best(pts, n, E_TARGET, mid)
        trace.append(dict(lam=mid, cost=r["cost"], hours=r["hours"], bound=r["priced"] - mid * H_cap))
        if r["hours"] <= H_cap + 1e-9:
            hi, feas = mid, r
        else:
            lo = mid
    fl = [t for t in trace if t["hours"] <= H_cap + 1e-9]
    best_feas = min(fl, key=lambda t: t["cost"]) if fl else dict(cost=None, hours=None, lam=None)
    t_lag = time.time() - t1

    t2 = time.time()
    exact = farm_best(pts, n, E_TARGET, 0.0, H_cap=H_cap) or dict(cost=None, EN=None, hours=None, crews=None)
    t_exact = time.time() - t2

    out = dict(farm=farm, H_cap=H_cap, E_target=E_TARGET, t_load_s=t_load,
               uncapped=dict(cost=base["cost"], EN=base["EN"], hours=base["hours"]),
               lagrange=dict(cost=best_feas["cost"], hours=best_feas["hours"], lam=best_feas["lam"], EN=feas["EN"] if feas else None,
                             dual_bound=max(t["bound"] for t in trace), time_s=t_lag, n_eval=len(trace)),
               exact_candidates=dict(cost=exact["cost"], EN=exact["EN"], hours=exact["hours"], crews=exact["crews"],
                                     time_s=t_exact),
               trace=trace)
    out["n_candidates"] = sum(len(d["A"]) for d in pts.values()); out["n_hour_priced"] = n_new
    json.dump(out, open(os.path.join(COUT, f"{farm}_lagrange{'_gen' if extra else ''}.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "trace"}, indent=1, default=float))


def min_hours(pts, n):
    r = knapsack(pts, n, E_TARGET, {k: d["hours"] * 1.0 for k, d in pts.items()}, H_cap=1e9)
    return r["obj"] if r else float("inf")


if __name__ == "__main__":
    cmd, farm = sys.argv[1], sys.argv[2]
    if cmd == "generate":
        generate(farm, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "run":
        run(farm, extra=False)
    elif cmd == "rungen":
        run(farm, extra=True)
