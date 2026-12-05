"""Farm planning with a crew-capacity limit (reviewer request: show a case where the exact
class decomposition no longer applies).

Constraint: the crew hours of the campaign now, summed over all towers and welds, may not exceed
H_cap (one rope-access crew and one inspection crew in a limited weather window).  The hours of
option o at detail i are h[i, o mod 6] of the cost model (inspection, HFMI, patch work).

With this constraint the farm front is no longer made of per-tower cost-risk Pareto points, so the
multiple-choice-knapsack decomposition used for the reference is not exact any more.  Compared:
  * MILP: the whole farm in one mixed-integer model (per-tower RLT linearisation of R2 stacked,
    shared mobilisation, the capacity row), HiGHS with a time limit; incumbent and dual bound;
  * QUBO (W-QUBO annealer): crew hours priced with a Lagrange multiplier lambda added to the cost
    objective (no slack bits), swept over lambda; only plans meeting the limit are kept;
  * the unconstrained farm optimum (decomposition) for reference, which violates the limit.

  python farm_capacity.py setup F30             -> H_cap from the unconstrained plan at E[N] = 0.3
  python farm_capacity.py qubo F30 <seed>
  python farm_capacity.py milp F30 <eps> <time_limit_s>
  python farm_capacity.py summary F30
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from exact import MILP
from farm import FOUT
from farm_opt import Farm, MOB_COST, MOB_KEY, P_ACCESS, _norm, N_READS, N_SWEEPS
from mooce.anneal_lr import SparseLR, anneal_lr
from mooce.pareto import nd_mask
from mooce.scalarize import das_dennis

COUT = os.path.join(os.path.dirname(FOUT), "capacity")
os.makedirs(COUT, exist_ok=True)
CAP_FRAC = 0.70           # H_cap = 70 % of the crew hours of the unconstrained plan at E[N] = 0.3


def hours_now_vec(F: Farm):
    """Crew hours of the campaign now for every QUBO variable (0 for access/mobilisation bits)."""
    v = np.zeros(F.n)
    for t in range(F.T):
        I = F.I[F.members[t]]
        for i in range(I.nd):
            for a in range(I.K):
                v[F.off[t] + I.var(i, a)] = I.h[i, a % 6]
    return v


def hours_now(F: Farm, A):
    A = np.atleast_2d(A)
    out = np.zeros(len(A))
    for t in range(F.T):
        I = F.I[F.members[t]]
        At = A[:, t * F.nd:(t + 1) * F.nd]
        out += I.h[np.arange(I.nd)[None, :], At % 6].sum(1)
    return out


def setup(farm):
    F = Farm(farm)
    D = json.load(open(os.path.join(os.path.dirname(FOUT), "..", "..", "paper_ideaA", "data", "farm_plans.json")))
    A = np.array(D[farm]["plans"]["opt03"]["A"]).reshape(1, -1)
    h = float(hours_now(F, A)[0])
    G = F.F_exact(A)[0]
    res = dict(H_plan=h, H_cap=CAP_FRAC * h, cost_plan=float(G[0]), EN_plan=float(G[1]),
               R2_plan=float(F.F_fast(A)[0, 1]))
    json.dump(res, open(os.path.join(COUT, f"{farm}_setup.json"), "w"), indent=1)
    print(res)


def qubo(farm, seed, lams=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2)):
    """W-QUBO sweeps with crew hours priced at lambda [kEUR/h] in the cost objective."""
    F = Farm(farm)
    S = json.load(open(os.path.join(COUT, f"{farm}_setup.json")))
    hv = hours_now_vec(F)
    nm, zs, zn = _norm(F)
    W = das_dennis(2, 39)
    t0 = time.time()
    keep = []
    for li, lam in enumerate(lams):
        cost_l = SparseLR(F.n, sp.csr_matrix((F.n, F.n)), hv * lam / zn[0], 0.0)   # normalised like the cost
        for wi, w in enumerate(W):
            H0 = SparseLR(F.n).iadd(nm[0], w[0]).iadd(cost_l, w[0]).iadd(nm[1], w[1]).iadd(F.pen, P_ACCESS)
            X, _ = anneal_lr(H0, F.struct, N_READS, N_SWEEPS, seed=seed * 7919 + 31 * wi + 100003 * li, check=False)
            X = F.repair(X)
            if len(X):
                keep.append(np.unique(F.plans(X), axis=0))
        print(farm, "lambda", lam, f"{time.time() - t0:.0f}s", flush=True)
    A = np.unique(np.vstack(keep), axis=0)
    ok = hours_now(F, A) <= S["H_cap"] + 1e-9
    A = A[ok]
    G = F.F_fast(A)
    m = nd_mask(G)
    A, G = A[m], G[m]
    Ge = F.F_exact(A)
    np.savez(os.path.join(COUT, f"{farm}_qubo_s{seed}.npz"), A=A, F=G, Fx=Ge, time=time.time() - t0,
             n_lam=len(lams))
    print("qubo", farm, seed, len(A), f"{time.time() - t0:.0f}s", flush=True)


class FarmMILP:
    """All towers in one MILP: block-diagonal per-tower RLT models, farm mobilisation, capacity."""

    def __init__(self, F: Farm):
        self.F = F
        blocks, A_rows, lo, hi = [], [], [], []
        self.tm = {k: MILP(I) for k, I in F.I.items()}
        offs, N = [], 0
        for t in range(F.T):
            offs.append(N); N += self.tm[F.members[t]].N
        self.offs = np.array(offs)
        self.mob = N + np.arange(3)
        self.N = N + 3
        mats, tot, risk, hrs, integ = [], np.zeros(self.N), np.zeros(self.N), np.zeros(self.N), np.zeros(self.N)
        for t in range(F.T):
            M = self.tm[F.members[t]]
            I = M.I
            mats.append(M.A); lo.append(M.lo); hi.append(M.hi)
            o = offs[t]
            tot[o:o + M.N] = M.obj["total"]; risk[o:o + M.N] = M.obj["risk"]; integ[o:o + M.N] = M.integ
            for i in range(I.nd):
                for a in range(I.K):
                    hrs[o + I.var(i, a)] = I.h[i, a % 6]
        Ab = sp.block_diag(mats + [sp.csr_matrix((0, 3))], format="lil")
        Ab = sp.vstack([Ab]).tolil()
        # farm mobilisation: y_tower(key, z) <= y_farm(key)
        extra = []
        for t in range(F.T):
            I = F.I[F.members[t]]
            for key, ymap in I.ykey.items():
                for z, v in ymap.items():
                    row = sp.lil_matrix((1, self.N)); row[0, offs[t] + v] = 1.0; row[0, self.mob[MOB_KEY[key]]] = -1.0
                    extra.append(row)
        E = sp.vstack(extra).tocsr()
        self.A = sp.vstack([Ab.tocsr(), E]).tocsr()
        self.lo = np.r_[np.concatenate(lo), -np.inf * np.ones(E.shape[0])]
        self.hi = np.r_[np.concatenate(hi), np.zeros(E.shape[0])]
        tot[self.mob] = MOB_COST
        integ[self.mob] = 1
        self.tot, self.risk, self.hrs, self.integ = tot, risk, hrs, integ

    def solve(self, eps_r2, H_cap, time_limit):
        cons = [LinearConstraint(self.A, self.lo, self.hi), LinearConstraint(self.risk[None], -np.inf, eps_r2),
                LinearConstraint(self.hrs[None], -np.inf, H_cap)]
        t0 = time.time()
        res = milp(self.tot, constraints=cons, integrality=self.integ, bounds=Bounds(0, 1),
                   options=dict(time_limit=time_limit, mip_rel_gap=1e-4, disp=False))
        return res, time.time() - t0

    def plan(self, x):
        F = self.F
        A = np.zeros(F.T * F.nd, int)
        for t in range(F.T):
            I = F.I[F.members[t]]
            xt = np.round(x[self.offs[t]:self.offs[t] + I.n]).astype(np.int8)
            A[t * F.nd:(t + 1) * F.nd] = I.plans(xt[None])[0]
        return A


def milp_run(farm, eps_r2, tl):
    F = Farm(farm)
    S = json.load(open(os.path.join(COUT, f"{farm}_setup.json")))
    t0 = time.time()
    M = FarmMILP(F)
    tb = time.time() - t0
    res, ts = M.solve(eps_r2, S["H_cap"], tl)
    out = dict(eps_r2=eps_r2, H_cap=S["H_cap"], N=int(M.N), rows=int(M.A.shape[0]), nnz=int(M.A.nnz),
               build_s=tb, solve_s=ts, status=int(res.status), message=str(res.message),
               bound=float(getattr(res, "mip_dual_bound", np.nan) or np.nan),
               gap=float(getattr(res, "mip_gap", np.nan) or np.nan))
    if res.x is not None:
        A = M.plan(res.x)
        Gf, Gx = F.F_fast(A[None])[0], F.F_exact(A[None])[0]
        out.update(cost=float(Gf[0]), R2=float(Gf[1]), EN=float(Gx[1]), hours=float(hours_now(F, A[None])[0]),
                   A=A.tolist())
    json.dump(out, open(os.path.join(COUT, f"{farm}_milp_eps{eps_r2:g}_tl{int(tl)}.json"), "w"), indent=1)
    print({k: v for k, v in out.items() if k != "A"}, flush=True)


def summary(farm, seeds=(1,)):
    """Best capacity-feasible QUBO plan at E[N] <= 0.3 vs the unconstrained optimum (a lower bound)."""
    F = Farm(farm)
    S = json.load(open(os.path.join(COUT, f"{farm}_setup.json")))
    out = dict(farm=farm, H_cap=S["H_cap"], H_plan=S["H_plan"], cost_unconstrained=S["cost_plan"],
               EN_unconstrained=S["EN_plan"], qubo={})
    for sd in seeds:
        d = np.load(os.path.join(COUT, f"{farm}_qubo_s{sd}.npz"))
        A, Fx = d["A"], d["Fx"]
        h = hours_now(F, A)
        ok = Fx[:, 1] <= S["EN_plan"] + 1e-9
        k = int(np.argmin(np.where(ok, Fx[:, 0], np.inf))) if ok.any() else None
        out["qubo"][str(sd)] = dict(n_front=int(len(A)), n_at_EN=int(ok.sum()), time_s=float(d["time"]),
                                    hours_max=float(h.max()), best=None if k is None else dict(
                                        cost=float(Fx[k, 0]), EN=float(Fx[k, 1]), hours=float(h[k]),
                                        gap_to_lower_bound_pct=float(100 * (Fx[k, 0] / S["cost_plan"] - 1))),
                                    front=[[float(a), float(b), float(c)] for (a, b), c in zip(Fx, h)])
    for fn in sorted(os.listdir(COUT)):
        if fn.startswith(f"{farm}_milp"):
            m = json.load(open(os.path.join(COUT, fn)))
            out.setdefault("milp", {})[fn] = {k: v for k, v in m.items() if k != "A"}
    json.dump(out, open(os.path.join(COUT, f"{farm}_summary.json"), "w"), indent=1)
    print(json.dumps({k: (v if k != "qubo" else {s: {kk: vv for kk, vv in q.items() if kk != "front"}
                                                for s, q in v.items()}) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    cmd, farm = sys.argv[1], sys.argv[2]
    if cmd == "setup":
        setup(farm)
    elif cmd == "qubo":
        qubo(farm, int(sys.argv[3]))
    elif cmd == "milp":
        milp_run(farm, float(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "summary":
        summary(farm)


def greedy(farm):
    """Repair heuristic (reviewer baseline): start from the unconstrained farm plan at E[N] = 0.3,
    (1) downgrade actions now with the least added quadratic risk per crew hour saved until the crew-hour
    limit holds, (2) then buy back risk with the cheapest moves that keep the limit (e.g. mid-term
    re-inspection, which needs no crew now) until the exact E[N] is back at the unconstrained value."""
    F = Farm(farm)
    S = json.load(open(os.path.join(COUT, f"{farm}_setup.json")))
    D = json.load(open(os.path.join(os.path.dirname(FOUT), "..", "..", "paper_ideaA", "data", "farm_plans.json")))
    A = np.array(D[farm]["plans"]["opt03"]["A"]).reshape(-1).copy()
    t0 = time.time()

    def tower_moves(t):
        I = F.I[F.members[t]]
        a = A[t * F.nd:(t + 1) * F.nd]
        C = np.repeat(a[None], F.nd * I.K, 0)
        idx = np.arange(F.nd * I.K)
        C[idx, idx // I.K] = idx % I.K
        G = I.F_fast(C, "bi")
        g0 = I.F_fast(a[None], "bi")[0]
        dh = I.h[idx // I.K, (idx % I.K) % 6] - I.h[idx // I.K, a[idx // I.K] % 6]
        return idx // I.K, idx % I.K, G[:, 0] - g0[0], G[:, 1] - g0[1], dh

    def best(score_fn, ok_fn):
        bs, bm = np.inf, None
        for t in range(F.T):
            i, o, dc, dr, dh = tower_moves(t)
            sc = np.where(ok_fn(dc, dr, dh), score_fn(dc, dr, dh), np.inf)
            k = int(np.argmin(sc))
            if sc[k] < bs:
                bs, bm = sc[k], (t, i[k], o[k])
        return bm

    H = lambda: float(hours_now(F, A[None])[0])            # noqa: E731
    steps = 0
    while H() > S["H_cap"] + 1e-9:
        m = best(lambda dc, dr, dh: dr / np.maximum(-dh, 1e-12), lambda dc, dr, dh: dh < -1e-9)
        A[m[0] * F.nd + m[1]] = m[2]; steps += 1
    target = S["EN_plan"]
    while F.F_exact(A[None])[0, 1] > target + 1e-9:
        room = S["H_cap"] - H()
        m = best(lambda dc, dr, dh: np.maximum(dc, 1e-9) / np.maximum(-dr, 1e-15),
                 lambda dc, dr, dh: (dr < -1e-12) & (dh <= room + 1e-9))
        if m is None:
            break
        A[m[0] * F.nd + m[1]] = m[2]; steps += 1
    G = F.F_exact(A[None])[0]
    out = dict(cost=float(G[0]), EN=float(G[1]), hours=H(), steps=steps, time_s=time.time() - t0,
               gap_to_lower_bound_pct=float(100 * (G[0] / S["cost_plan"] - 1)), A=A.tolist())
    json.dump(out, open(os.path.join(COUT, f"{farm}_greedy.json"), "w"), indent=1)
    print({k: v for k, v in out.items() if k != "A"}, flush=True)


if __name__ == "__main__" and sys.argv[1] == "greedy":
    greedy(sys.argv[2])
