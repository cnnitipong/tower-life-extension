"""Farm-level planning: QUBO model, exact decomposition reference, baselines, solvers.

  python farm_opt.py ref <farm>                    decomposition reference front (needs class fronts)
  python farm_opt.py run <farm> <method> <s0> <s1> W / PBI / NSGA / NSGA10 runs (bi-objective)
  python farm_opt.py analyze <farm>                baselines, indicators, JSON, figure

Variables: per tower the single-tower block of its class (one-hot x[i,a] over K=12 options,
section access yI, yE, yI2) plus three farm mobilisation bits (now crew, rope-access team,
mid-term crew).  Penalty sum y_tower (1 - y_farm) on top of each tower's access penalty.
Objectives: farm total cost (incl. lost production and mobilisation) and
R2_farm = sum_t R2_t  (per-tower second-order risk under the farm posterior; the exact
counterpart is E[N] = sum_t P_t).

Decomposition reference.  For a fixed set of mobilised teams the towers only interact through
the sums, so every farm Pareto point is made of per-tower Pareto points of the allowed option
subset.  Per class and subset the exact eps-constraint MILP fronts (exact.py, gap-filled) give
those points; a multiple-choice knapsack MILP (towers of a class are interchangeable: integer
counts per front point) then gives min cost s.t. R2_farm <= eps, for each of the four subsets;
the reference is the ND union.  It is exact up to the completeness of the per-class fronts, and
is united with every solver result.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

import rbi
from farm import FOUT, MOB, SUBSETS
from mooce.anneal import VarStructure
from mooce.anneal_lr import SparseLR, anneal_lr
from mooce.pareto import nd_mask
from mooce.scalarize import das_dennis, pbi_values
from problem import OUT, Instance, fname

P_ACCESS = 2.0
THETA = 5.0
N_READS, N_SWEEPS = 16, 600
MOB_KEY = {"I": 0, "E": 1, "I2_1": 2}
MOB_COST = np.array([MOB["now"], MOB["E"], MOB["R"]])


def _toS(m):
    return SparseLR(m.n, sp.csr_matrix(m.J), m.h, m.c)


class Farm:
    def __init__(self, farm):
        L = json.load(open(os.path.join(FOUT, f"{farm}_layout.json")))
        self.farm = farm
        self.info = L["classes"]
        self.members = np.array(L["members"])
        self.mult = np.array(L["mult"])
        self.I = {c["k"]: Instance(c["name"]) for c in self.info}
        I0 = self.I[0]
        self.T, self.nd, self.K = len(self.members), I0.nd, I0.K
        self.nb = I0.n
        self.off = np.arange(self.T) * self.nb
        self.mob = self.T * self.nb + np.arange(3)
        self.n = self.T * self.nb + 3
        groups = [self.off[t] + I0.K * i + np.arange(I0.K) for t in range(self.T) for i in range(self.nd)]
        self.struct = VarStructure(self.n, groups=groups)
        Is = [self.I[k] for k in self.members]
        pad = lambda v, extra: np.r_[np.concatenate(v), extra]
        self.m_total = SparseLR(self.n, sp.block_diag([sp.csr_matrix(I.m_total.J) for I in Is] + [sp.csr_matrix((3, 3))]),
                                pad([I.m_total.h for I in Is], MOB_COST), sum(I.m_total.c for I in Is))
        self.m_risk = SparseLR(self.n, sp.block_diag([sp.csr_matrix(I.m_risk.J) for I in Is] + [sp.csr_matrix((3, 3))]),
                               pad([I.m_risk.h for I in Is], np.zeros(3)), sum(I.m_risk.c for I in Is))
        Jp = sp.block_diag([sp.csr_matrix(I.pen_access.J) for I in Is] + [sp.csr_matrix((3, 3))]).tolil()
        hp = pad([I.pen_access.h for I in Is], np.zeros(3))
        for t, I in enumerate(Is):
            for key, ymap in I.ykey.items():
                for z, v in ymap.items():
                    y, f = self.off[t] + v, self.mob[MOB_KEY[key]]
                    hp[y] += 1.0; Jp[y, f] -= 1.0; Jp[f, y] -= 1.0
        self.pen = SparseLR(self.n, Jp.tocsr(), hp, 0.0)

    # ------------------------------------------------------------ encoding
    def plans(self, X):
        X = np.atleast_2d(X)
        A = np.zeros((len(X), self.T * self.nd), int)
        for t in range(self.T):
            A[:, t * self.nd:(t + 1) * self.nd] = self.I[self.members[t]].plans(X[:, self.off[t]:self.off[t] + self.nb])
        return A

    def encode(self, A):
        A = np.atleast_2d(A)
        X = np.zeros((len(A), self.n), np.int8)
        for t in range(self.T):
            X[:, self.off[t]:self.off[t] + self.nb] = self.I[self.members[t]].encode(A[:, t * self.nd:(t + 1) * self.nd])
        for key, j in MOB_KEY.items():
            cols = [self.off[t] + v for t in range(self.T) for v in self.I[self.members[t]].ykey[key].values()]
            X[:, self.mob[j]] = X[:, cols].any(1)
        return X

    def feasible(self, X):
        X = np.atleast_2d(X)
        return self.struct.is_feasible(X) & (self.pen.energy(X) < 0.5)

    def repair(self, X):
        X = np.atleast_2d(X)
        return self.encode(self.plans(X[self.struct.is_feasible(X)]))

    # ------------------------------------------------------------ objectives
    def F_fast(self, A, form="bi"):
        """(farm total cost, R2_farm) for flat plans A (k x T*nd)."""
        A = np.atleast_2d(A)
        cost = np.zeros(len(A)); risk = np.zeros(len(A))
        need = np.zeros((len(A), 3), bool)
        for t in range(self.T):
            I = self.I[self.members[t]]
            At = A[:, t * self.nd:(t + 1) * self.nd]
            F = I.F_fast(At, "bi")
            cost += F[:, 0]; risk += F[:, 1]
            b, r = At % 6, At // 6
            need[:, 0] |= (b > 0).any(1); need[:, 1] |= np.isin(b, (4, 5)).any(1); need[:, 2] |= (r > 0).any(1)
        return np.column_stack([cost + need @ MOB_COST, risk])

    def tower_P(self, A):
        """Exact per-tower P_sys (k x T)."""
        A = np.atleast_2d(A)
        out = np.zeros((len(A), self.T))
        for t in range(self.T):
            out[:, t] = rbi.psys_exact(self.I[self.members[t]].tab, A[:, t * self.nd:(t + 1) * self.nd])
        return out

    def P_any(self, A):
        """Exact P(at least one tower fails) with common U and G (quadrature)."""
        A = np.atleast_2d(A)
        w = self.I[0].tab["w"]
        out = np.zeros(len(A))
        for r, a in enumerate(A):
            ls = np.zeros(w.size)
            for t in range(self.T):
                p = self.I[self.members[t]].tab["p"]
                at = a[t * self.nd:(t + 1) * self.nd]
                ls += np.log1p(-np.minimum(p[np.arange(self.nd), at, :], 1 - 1e-15)).sum(0)
            out[r] = np.sum(w * (1 - np.exp(ls)))
        return out

    def F_exact(self, A):
        """(farm total cost, exact E[N])."""
        F = self.F_fast(A)
        F[:, 1] = self.tower_P(A).sum(1)
        return F

    def norm_bounds(self):
        A0 = np.zeros((1, self.T * self.nd), int)
        A5 = A0 + (self.K - 1)
        F0, F5 = self.F_fast(A0)[0], self.F_fast(A5)[0]
        return np.array([0.0, F5[1]]), np.array([F5[0], F0[1]])


# ------------------------------------------------------------------ decomposition reference
def class_points(F: Farm, k, tag):
    """Per-tower candidate points (plans, cost, R2) of class k admissible in subset tag: the
    gap-filled MILP fronts of that subset and of every narrower subset, ND-filtered."""
    I = F.I[k]
    name = [c["name"] for c in F.info if c["k"] == k][0]
    fes, re = SUBSETS[tag]
    As = []
    for t2, (f2, r2) in SUBSETS.items():
        if (f2 and not fes) or (r2 and not re):
            continue
        fn = os.path.join(OUT, f"{fname(name)}_milp_bi{t2}.npz")
        if os.path.exists(fn):
            As.append(np.load(fn)["A"])
    A = np.unique(np.vstack(As + [np.zeros((1, F.nd), int)]), axis=0)
    G = I.F(A, "bi")
    m = nd_mask(G)
    o = np.argsort(G[m, 0])
    return A[m][o], G[m][o]


def mckp_front(F: Farm, tag, n_eps=120):
    """Min farm tower-cost s.t. R2_farm <= eps over per-class points (integer counts)."""
    cls = [c["k"] for c in F.info]
    cnt = {c["k"]: c["n"] for c in F.info}
    pts = {k: class_points(F, k, tag) for k in cls}
    var = [(k, j) for k in cls for j in range(len(pts[k][1]))]
    c = np.array([pts[k][1][j, 0] for k, j in var])
    r = np.array([pts[k][1][j, 1] for k, j in var])
    Aeq = np.zeros((len(cls), len(var)))
    for v, (k, j) in enumerate(var):
        Aeq[cls.index(k), v] = 1
    beq = np.array([cnt[k] for k in cls], float)
    rmin = sum(cnt[k] * pts[k][1][:, 1].min() for k in cls)
    rmax = sum(cnt[k] * pts[k][1][:, 1].max() for k in cls)
    sols = []
    for e in np.r_[np.geomspace(rmin * 1.0002, rmax, n_eps), np.linspace(rmin * 1.0002, rmax, n_eps // 2)]:
        res = milp(c + 1e-7 * r, constraints=[LinearConstraint(Aeq, beq, beq), LinearConstraint(r[None], -np.inf, e)],
                   integrality=np.ones(len(var)), bounds=Bounds(0, np.repeat(beq, [len(pts[k][1]) for k in cls])),
                   options=dict(time_limit=60, mip_rel_gap=1e-7))
        if res.x is None:
            continue
        n = np.round(res.x).astype(int)
        # expand counts to a farm plan
        a = np.zeros(F.T * F.nd, int)
        pool = {k: [] for k in cls}
        for v, (k, j) in enumerate(var):
            pool[k] += [j] * n[v]
        for t in range(F.T):
            k = F.members[t]
            j = pool[k].pop()
            a[t * F.nd:(t + 1) * F.nd] = pts[k][0][j]
        sols.append(a)
    return np.unique(np.array(sols), axis=0)


def reference(farm):
    F = Farm(farm)
    t0 = time.time()
    As = [mckp_front(F, tag) for tag in SUBSETS]
    A = np.unique(np.vstack(As), axis=0)
    G = F.F_fast(A)
    m = nd_mask(G)
    A = A[m]
    np.savez(os.path.join(FOUT, f"{farm}_ref.npz"), A=A, F=F.F_fast(A), Fx=F.F_exact(A), time=time.time() - t0,
             n_sub=np.array([len(a) for a in As]))
    print(farm, "reference", len(A), "points", f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ solvers
def _norm(F: Farm):
    zs, zn = F.norm_bounds()
    s = 1.0 / (zn - zs)
    nc = SparseLR(F.n).iadd(F.m_total, s[0]); nc.c -= zs[0] * s[0]
    nr = SparseLR(F.n).iadd(F.m_risk, s[1]); nr.c -= zs[1] * s[1]
    return [nc, nr], zs, zn


def sweep(F: Farm, method, seed, seq_iters=4):
    nm, zs, zn = _norm(F)
    W = das_dennis(2, 39)
    pen = F.pen
    Xs = []
    for wi, w in enumerate(W):
        sd = seed * 7919 + 31 * wi
        H0 = SparseLR(F.n).iadd(nm[0], w[0]).iadd(nm[1], w[1]).iadd(pen, P_ACCESS)
        X, _ = anneal_lr(H0, F.struct, N_READS, N_SWEEPS, seed=sd, check=wi == 0)
        pool = [X]
        if method == "PBI":
            ok = F.feasible(X)
            Xf = X[ok] if ok.any() else X
            Fn = np.column_stack([m.energy(Xf) for m in nm])
            g = pbi_values(Fn, w, THETA)
            x0, g0 = Xf[np.argmin(g)].copy(), g.min()
            lam = w + 1e-3; lh = lam / np.linalg.norm(lam)
            for it in range(seq_iters):
                d1 = SparseLR(F.n).iadd(nm[0], lh[0]).iadd(nm[1], lh[1])
                lins = [nm[0].linearize(x0), nm[1].linearize(x0)]
                Lr = SparseLR(F.n, A=np.array([l[0] for l in lins]), alpha=np.array([l[1] for l in lins]),
                              Pm=np.eye(2) - np.outer(lh, lh), theta=THETA)
                H = d1.iadd(Lr).iadd(pen, P_ACCESS * (1 + THETA))
                init = np.vstack([x0[None, :]] * (N_READS // 4) + [Xf[: max(1, N_READS // 4)]])
                Xa, _ = anneal_lr(H, F.struct, N_READS, N_SWEEPS, seed=sd + 1000 * (it + 1), check=False)
                Xb, _ = anneal_lr(H, F.struct, len(init), max(100, N_SWEEPS // 2), seed=sd + 2000 * (it + 1),
                                  init=init, check=False)
                Xn = np.vstack([Xa, Xb]); pool.append(Xn)
                ok = F.feasible(Xn)
                if not ok.any():
                    continue
                Xf = Xn[ok]
                g = pbi_values(np.column_stack([m.energy(Xf) for m in nm]), w, THETA)
                if g.min() < g0 - 1e-9:
                    g0, x0 = g.min(), Xf[np.argmin(g)].copy()
                else:
                    break
        Xs.append(np.vstack(pool))
    X = F.repair(np.vstack(Xs))
    A = np.unique(F.plans(X), axis=0)
    G = F.F_fast(A)
    m = nd_mask(G)
    return A[m], G[m]


class _Adapter:
    def __init__(self, F):
        self.F, self.nd, self.K = F, F.T * F.nd, F.K

    def F_fast(self, A, form="bi"):
        return self.F.F_fast(A)


def run(farm, method, s0, s1):
    from bench import nsga
    F = Farm(farm)
    for s in range(s0, s1):
        fn = os.path.join(FOUT, f"{farm}_{method}_s{s}.npz")
        if os.path.exists(fn):
            continue
        t = time.time()
        if method in ("W", "PBI"):
            A, G = sweep(F, method, s)
            ev = 0
        else:
            bfn = os.path.join(FOUT, f"{farm}_budget.json")
            if not os.path.exists(bfn):
                tw = [float(np.load(os.path.join(FOUT, f"{farm}_W_s{q}.npz"))["time"]) for q in range(3)]
                t1 = time.time(); _, _, e1 = nsga(_Adapter(F), "bi", 3000, 0); rate = e1 / (time.time() - t1)
                json.dump(dict(t_anneal=float(np.median(tw)), rate=rate, evals=int(np.median(tw) * rate)), open(bfn, "w"))
            b = json.load(open(bfn))
            A, G, ev = nsga(_Adapter(F), "bi", b["evals"] * (10 if method == "NSGA10" else 1), s)
        np.savez(fn, A=A, F=G, time=time.time() - t, evals=ev)
        print(farm, method, s, len(G), f"{time.time() - t:.1f}s", flush=True)


# ------------------------------------------------------------------ analysis
METHODS = ("W", "PBI", "NSGA", "NSGA10")


def _cost_at(F, p):
    ok = F[:, 1] <= p * (1 + 1e-9)
    return F[ok, 0].min() if ok.any() else np.inf


def _nd(A, G):
    m = nd_mask(G)
    o = np.argsort(G[m, 0])
    return A[m][o], G[m][o]


def baselines(F: Farm):
    """Engineering baselines as farm plan sets (flat plans)."""
    from studies import rule_plans
    pts = {}
    for c in F.info:
        k = c["k"]
        for tag in SUBSETS:
            A, _ = class_points(F, k, tag)
            pts[(k, tag)] = (A, F.I[k].F(A, "bi", "exact"))      # (cost, exact P_tower)
    out = {}
    lv = np.geomspace(5e-4, 0.08, 60)
    mobc = {tag: MOB["now"] + (MOB["E"] if f else 0) + (MOB["R"] if r else 0) for tag, (f, r) in SUBSETS.items()}

    def per_tower(choose):
        P = []
        for r in lv:
            a = np.zeros(F.T * F.nd, int); ok = True
            for t in range(F.T):
                x = choose(F.members[t], r)
                if x is None:
                    ok = False; break
                a[t * F.nd:(t + 1) * F.nd] = x
            if ok:
                P.append(a)
        return np.array(P)

    def uniform(k, r):                       # same tower reliability target, full option set
        A, G = pts[(k, "")]
        ok = G[:, 1] <= r
        return A[ok][np.argmin(G[ok, 0])] if ok.any() else None

    def alone(k, r):                         # every tower its own project, pays its own mobilisation
        best = None
        for tag in SUBSETS:
            A, G = pts[(k, tag)]
            ok = G[:, 1] <= r
            if ok.any():
                j = np.argmin(G[ok, 0])
                cst = G[ok, 0][j] + (mobc[tag] if G[ok, 0][j] > 0 else 0)
                if best is None or cst < best[0]:
                    best = (cst, A[ok][j])
        return None if best is None else best[1]

    out["uniform reliability target"] = per_tower(uniform)
    out["tower-by-tower (own mobilisation)"] = per_tower(alone)
    worst = max(F.info, key=lambda c: (c["mult"], c["low_toughness"]))["k"]
    Aw, _ = pts[(worst, "")]
    out["same plan everywhere"] = np.array([np.tile(a, F.T) for a in Aw])
    lab = "Fe-SMA top-k, inspect rest +re-insp"
    R = {c["k"]: rule_plans(F.I[c["k"]])[lab] for c in F.info}
    out["best rule on every tower"] = np.array([np.concatenate([R[F.members[t]][j] for t in range(F.T)])
                                                for j in range(F.nd + 1)])
    return out


def analyze(farm):
    from mooce.pareto import hypervolume, igd_plus, normalize
    F = Farm(farm)
    d = np.load(os.path.join(FOUT, f"{farm}_ref.npz"))
    Aref = d["A"]
    runs = {m: [] for m in METHODS}
    for m in METHODS:
        for s in range(20):
            fn = os.path.join(FOUT, f"{farm}_{m}_s{s}.npz")
            if os.path.exists(fn):
                z = np.load(fn)
                runs[m].append((z["A"], z["F"], float(z["time"]), int(z["evals"])))
    allA = np.unique(np.vstack([Aref] + [r[0] for m in METHODS for r in runs[m]]), axis=0)
    G = F.F_fast(allA)
    Rq = G[nd_mask(G)]
    res = dict(farm=farm, n_towers=F.T, n_vars=F.n, classes=F.info, ref_time=float(d["time"]))
    # reference beaten by solvers? (QUBO space)
    Gr = F.F_fast(Aref)
    res["ref_points"] = int(len(Aref))
    res["ref_share_on_union"] = float(np.mean([any(np.all(np.isclose(g, Rq), 1)) for g in Gr]))
    lo, hi = Rq.min(0), Rq.max(0)
    ref_pt = np.ones(2) * 1.1
    hv_ref = hypervolume(normalize(Rq, lo, hi), ref_pt)
    rq = {}
    for m in METHODS:
        hv = [hypervolume(normalize(r[1], lo, hi), ref_pt) / hv_ref for r in runs[m]]
        ig = [igd_plus(normalize(r[1], lo, hi), normalize(Rq, lo, hi)) for r in runs[m]]
        # cost gap to the union front at equal R2 (median over the union front points)
        # only where the run reaches the union risk level; coverage reported separately
        gaps, cov = [], []
        for r in runs[m]:
            gg = np.array([100 * (_cost_at(r[1], q[1]) - q[0]) / max(q[0], 1e-9) for q in Rq if q[0] > 1])
            fin = np.isfinite(gg)
            cov.append(float(fin.mean()))
            gaps.append(float(np.median(gg[fin])) if fin.any() else np.nan)
        rq[m] = dict(n=len(hv), HV_med=float(np.median(hv)) if hv else None,
                     HV_q=[float(np.quantile(hv, .25)), float(np.quantile(hv, .75))] if hv else None,
                     IGD_med=float(np.median(ig)) if ig else None, gap_med=float(np.nanmedian(gaps)) if gaps else None,
                     gap_q=[float(np.nanquantile(gaps, .25)), float(np.nanquantile(gaps, .75))] if gaps else None,
                     coverage_med=float(np.median(cov)) if cov else None,
                     time_med=float(np.median([r[2] for r in runs[m]])) if hv else None)
    res["solvers_qubo_space"] = rq
    # engineering space: exact E[N]
    B = baselines(F)
    pool = [allA] + [b for b in B.values() if len(b)]
    Aall = np.unique(np.vstack(pool), axis=0)
    Ex = F.F_exact(Aall)
    Aopt, Fopt = _nd(Aall, Ex)
    res["opt_front"] = Fopt.tolist()
    lv = np.geomspace(max(Fopt[:, 1].min() * 1.05, 0.02), 1.0, 30)
    res["baselines"] = {}
    curves = {"optimised (farm)": Fopt}
    for lab, Ab in B.items():
        if not len(Ab):
            continue
        Fb = F.F_exact(Ab); _, Fb = _nd(Ab, Fb)
        curves[lab] = Fb
        sv = [100 * (_cost_at(Fb, p) - _cost_at(Fopt, p)) / _cost_at(Fb, p) for p in lv if np.isfinite(_cost_at(Fb, p))]
        res["baselines"][lab] = dict(saving_med=float(np.median(sv)) if sv else None,
                                     saving_range=[float(np.min(sv)), float(np.max(sv))] if sv else None,
                                     cost_at={f"{p:g}": float(_cost_at(Fb, p)) for p in (0.1, 0.3, 1.0)})
    res["opt_cost_at"] = {f"{p:g}": float(_cost_at(Fopt, p)) for p in (0.1, 0.3, 1.0)}
    # solvers in engineering space
    for m in METHODS:
        if not runs[m]:
            continue
        sv, tg = [], {f"{p:g}": [] for p in (0.1, 0.3, 1.0)}
        for r in runs[m]:
            Fe = F.F_exact(r[0]); _, Fe = _nd(r[0], Fe)
            sv.append(float(np.mean([100 * (_cost_at(Fe, p) - _cost_at(Fopt, p)) / _cost_at(Fopt, p) for p in lv
                                     if np.isfinite(_cost_at(Fe, p))] or [np.nan])))
            for p in (0.1, 0.3, 1.0):
                tg[f"{p:g}"].append(100 * (_cost_at(Fe, p) - _cost_at(Fopt, p)) / _cost_at(Fopt, p))
        rq[m]["eng_gap_mean_med"] = float(np.nanmedian(sv))
        rq[m]["eng_gap_at_EN"] = {k: dict(med=float(np.median(v)), best=float(np.min(v)), worst=float(np.max(v)))
                                  for k, v in tg.items()}
    # P(any) vs E[N], risk allocation at E[N] = 0.3
    sel = np.unique(np.linspace(0, len(Aopt) - 1, 12).astype(int))
    pa = F.P_any(Aopt[sel])
    res["P_any_vs_EN"] = [[float(Fopt[i, 1]), float(p)] for i, p in zip(sel, pa)]
    j = int(np.argmin(np.abs(np.log(Fopt[:, 1] / 0.3))))
    Pt = F.tower_P(Aopt[j])[0]
    res["alloc_EN03"] = dict(EN=float(Fopt[j, 1]), cost=float(Fopt[j, 0]), P_tower=Pt.tolist(),
                             mult=F.mult.tolist(), low=[bool(F.info[k]["low_toughness"]) for k in F.members])
    Bu = B["uniform reliability target"]; Fu = F.F_exact(Bu)
    ju = int(np.argmin(np.abs(np.log(Fu[:, 1] / 0.3))))
    res["alloc_uniform_EN03"] = dict(EN=float(Fu[ju, 1]), cost=float(Fu[ju, 0]), P_tower=F.tower_P(Bu[ju])[0].tolist())
    a = Aopt[j].reshape(F.T, F.nd)
    res["mix_EN03"] = dict(FeSMA_towers=int(np.isin(a % 6, (4, 5)).any(1).sum()), reinsp_towers=int((a >= 6).any(1).sum()),
                           untouched_towers=int((a == 0).all(1).sum()))
    json.dump(res, open(os.path.join(FOUT, f"{farm}_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("opt_front", "alloc_EN03", "alloc_uniform_EN03",
                                                              "classes", "P_any_vs_EN")}, indent=1))
    print("P_any vs E[N]:", [(round(a, 3), round(b, 3)) for a, b in res["P_any_vs_EN"]])
    figure(F, res, curves, rq)
    return res


def figure(F, res, curves, rq):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
    L = json.load(open(os.path.join(FOUT, f"{F.farm}_layout.json")))
    pos = np.array(L["pos"])
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[0.9, 1.3, 1, 0.95]))
    a = ax[0]
    Pt = np.array(res["alloc_EN03"]["P_tower"]) * 100
    sc = a.scatter(pos[:, 0], pos[:, 1], c=Pt, cmap="Greys", s=(10 + 50 * (F.mult - F.mult.min()) / np.ptp(F.mult)) * (12 / F.T) ** 0.5,
                   edgecolors="k", linewidths=0.5, vmin=0)
    low = np.array(res["alloc_EN03"]["low"])
    a.scatter(pos[low, 0], pos[low, 1], marker="x", c="k", s=14, linewidths=0.6)
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    a.set_title("(a) farm layout", fontsize=7.5)
    a.text(0.5, -0.06, "size: wake damage, shade: tower P [%]\nat E[N]=0.3, x: K$_{mat}$ 50", transform=a.transAxes,
           ha="center", va="top", fontsize=5.5)
    plt.colorbar(sc, ax=a, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    th = np.deg2rad(210.0)
    a.annotate("", xy=(pos[:, 0].mean(), pos[:, 1].mean()), xytext=(pos[:, 0].mean() + 9 * np.sin(th), pos[:, 1].mean() + 9 * np.cos(th)),
               arrowprops=dict(arrowstyle="->", lw=0.6))
    b = ax[1]
    sty = [("k", "-", 1.4), ("0.45", "--", 1.0), ("0.3", ":", 1.1), ("0.6", "-.", 1.0), ("0.2", (0, (1, 3)), 1.0)]
    short = {"optimised (farm)": "farm optimum", "uniform reliability target": "uniform P target",
             "tower-by-tower (own mobilisation)": "tower by tower", "same plan everywhere": "same plan, all towers",
             "best rule on every tower": "best rule, all towers"}
    for (lab, Fc), (col, ls, lw) in zip(curves.items(), sty):
        b.step(Fc[:, 0], Fc[:, 1], where="post", color=col, ls=ls, lw=lw, label=short.get(lab, lab))
    b.set_yscale("log"); b.set_xlim(0, np.percentile(curves["optimised (farm)"][:, 0], 90))
    b.set_ylim(curves["optimised (farm)"][:, 1].min() * 0.8, 3)
    b.set_xlabel("farm total cost [kEUR]"); b.set_ylabel("E[N] tower failures, 15 yr")
    b.legend(frameon=False, fontsize=5.5, loc="upper right"); b.set_title("(b) farm plan vs baselines", fontsize=7.5)
    c = ax[2]
    Pu = np.array(res["alloc_uniform_EN03"]["P_tower"]) * 100
    c.scatter(F.mult[~low], Pt[~low], s=12, c="k", label="farm optimum")
    c.scatter(F.mult[low], Pt[low], s=16, c="k", marker="x", label="farm optimum, K$_{mat}$ 50")
    c.scatter(F.mult, Pu, s=12, facecolors="none", edgecolors="0.5", label="uniform target")
    c.set_xlabel("wake damage multiplier"); c.set_ylabel("tower P [%]")
    c.legend(frameon=False, fontsize=5.5); c.set_title("(c) risk allocation, E[N]=0.3", fontsize=7.5)
    d = ax[3]
    ms = [m for m in METHODS if rq[m].get("HV_med") is not None]
    med = np.array([rq[m]["gap_med"] for m in ms]); q = np.array([rq[m]["gap_q"] for m in ms])
    d.bar(range(len(ms)), med, color="0.6", edgecolor="k", lw=0.4,
          yerr=np.vstack([med - q[:, 0], q[:, 1] - med]), error_kw=dict(lw=0.6, capsize=2))
    for i, m in enumerate(ms):
        d.text(i, q[i, 1] * 1.3, f"{100 * rq[m]['coverage_med']:.0f}%", ha="center", fontsize=5.5)
    d.text(0.03, 0.97, "label: front coverage", transform=d.transAxes, fontsize=5.5, va="top")
    d.set_yscale("log"); d.set_ylim(0.1, max(q[:, 1].max() * 4, 10))
    d.set_xticks(range(len(ms))); d.set_xticklabels(ms, fontsize=6, rotation=30)
    d.set_ylabel("cost gap to best-known front [%]"); d.set_title("(d) solvers", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figs", f"farm_{F.farm}.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "figs", f"farm_{F.farm}.pdf"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ref":
        reference(sys.argv[2])
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "analyze":
        analyze(sys.argv[2])
