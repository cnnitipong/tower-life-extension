"""Exact references.

  python exact.py enum A8           exhaustive enumeration (6^8 plans): exact bi/tri
                                    fronts in the QUBO objectives (R2 risk) and the
                                    true front in (total cost, exact P_sys)
  python exact.py milp <inst> bi [noreinsp | r=k] [eps=N] [tl=s]
                                    eps-constraint MILP (HiGHS) for (total cost, R2);
                                    r=k: re-inspection only at the k-th offered time
  python exact.py fill <inst> [noreinsp | r=k]   fill cost gaps of a saved front
  python exact.py milp <inst> tri   eps-grid MILP for (cost, downtime, R2)

R2 products x_ia x_jb are linearised exactly with the one-hot (RLT) form
  sum_b w_iajb = x_ia,  sum_a w_iajb = x_jb,  w >= 0.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from problem import OUT, Instance, needs, fname
import rbi
from mooce.pareto import nd_mask


# ------------------------------------------------------------------ enumeration
def enum(name):
    I = Instance(name)
    nd = I.nd
    tot = 6 ** nd
    t = time.time()
    Fb, Ft, Pex = [], [], []
    p, w = I.tab["p"], I.tab["w"]
    for s in range(0, tot, 50_000):
        idx = np.arange(s, min(tot, s + 50_000))
        A = np.stack(np.unravel_index(idx, (6,) * nd), 1)
        Fb.append(I.F_fast(A, "bi")); Ft.append(I.F_fast(A, "tri"))
        prod = np.ones((len(A), p.shape[2]))
        for i in range(nd):
            prod *= 1 - p[i, A[:, i], :]
        Pex.append((1 - prod) @ w)
    Fb = np.vstack(Fb); Ft = np.vstack(Ft); Pex = np.concatenate(Pex)
    print("enumerated", tot, f"{time.time() - t:.1f}s", flush=True)
    res = {}
    mb = nd_mask(Fb); mt = nd_mask(Ft)
    Ftrue = np.column_stack([Fb[:, 0], Pex]); mtrue = nd_mask(Ftrue)
    allidx = np.arange(tot)
    for key, m in (("bi", mb), ("tri", mt), ("true", mtrue)):
        ids = allidx[m]
        A = np.stack(np.unravel_index(ids, (6,) * nd), 1)
        res[key] = A
        print(key, "front size", len(ids))
    np.savez(os.path.join(OUT, f"{name}_exact.npz"), A_bi=res["bi"], A_tri=res["tri"], A_true=res["true"],
             F_bi=Fb[mb], F_tri=Ft[mt], F_true=Ftrue[mtrue], P_bi=Pex[mb],
             # R2 vs exact over a random subsample for the fidelity analysis
             fid_R2=Fb[::97, 1], fid_P=Pex[::97], fid_R1=None if False else np.zeros(0))
    # first-order (independence) risk over the same subsample
    ids = np.arange(0, tot, 97)
    A = np.stack(np.unravel_index(ids, (6,) * nd), 1)
    R1 = I.s1[np.arange(nd), A].sum(1)
    d = dict(np.load(os.path.join(OUT, f"{name}_exact.npz"), allow_pickle=True))
    d["fid_R1"] = R1
    np.savez(os.path.join(OUT, f"{name}_exact.npz"), **d)


# ------------------------------------------------------------------ MILP
def restrict_tag(no_reinsp=False, only_r=None, no_fes=False):
    t = "_nofes" if no_fes else ""
    if no_reinsp:
        return t + "_noreinsp"
    return t + (f"_r{only_r}" if only_r else "")


def forbidden(I, tag):
    """Variables fixed to 0 for a restricted option set (tag parts may be combined):
    '_noreinsp' no re-inspection; '_r<k>' re-inspection only at the k-th offered time;
    '_nofes' no Fe-SMA patch (farm without a rope-access team)."""
    out = set()
    for p in tag.split("_")[1:]:
        for i in range(I.nd):
            for a in range(I.K):
                if (p == "noreinsp" and a >= 6) or (p == "nofes" and a % 6 in (4, 5)) or \
                        (p[:1] == "r" and p[1:].isdigit() and a >= 6 and a // 6 != int(p[1:])):
                    out.add(I.var(i, a))
    return sorted(out)


class MILP:
    def __init__(self, I: Instance, tol=1e-10):
        self.I = I
        nd, nx, K = I.nd, I.n_x, I.K
        self.ny = I.n - nx
        pairs = []
        for i in range(nd):
            for j in range(i + 1, nd):
                if I.s2[i, :, j, :].max() > tol:
                    pairs.append((i, j))
        self.pairs = pairs
        self.nw = K * K * len(pairs)
        self.N = I.n + self.nw
        rows, cols, vals = [], [], []
        r = 0
        lo, hi = [], []
        # one-hot
        for i in range(nd):
            for a in range(K):
                rows.append(r); cols.append(I.var(i, a)); vals.append(1.0)
            lo.append(1); hi.append(1); r += 1
        # access: x_ia - y <= 0
        for i, d in enumerate(I.dets):
            z = d["sec"]
            for a in range(K):
                for key in needs(a):
                    rows += [r, r]; cols += [I.var(i, a), I.ykey[key][z]]; vals += [1.0, -1.0]
                    lo.append(-np.inf); hi.append(0); r += 1
        # RLT linearisation
        risk = np.zeros(self.N)
        risk[:nx] = I.m_risk.h[:nx]
        for k, (i, j) in enumerate(pairs):
            base = I.n + K * K * k
            for a in range(K):
                for b in range(K):
                    risk[base + K * a + b] = -I.s2[i, a, j, b]
            for a in range(K):
                rows += [r] * (K + 1); cols += [base + K * a + b for b in range(K)] + [I.var(i, a)]
                vals += [1.0] * K + [-1.0]; lo.append(0); hi.append(0); r += 1
            for b in range(K):
                rows += [r] * (K + 1); cols += [base + K * a + b for a in range(K)] + [I.var(j, b)]
                vals += [1.0] * K + [-1.0]; lo.append(0); hi.append(0); r += 1
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(r, self.N))
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
        self.integ = np.r_[np.ones(I.n), np.zeros(self.nw)]
        self.obj = {}
        pad = np.zeros(self.nw)
        self.obj["total"] = np.r_[I.m_total.h, pad]
        self.obj["cost"] = np.r_[I.m_cost.h, pad]
        self.obj["down"] = np.r_[I.m_down.h, pad]
        self.obj["risk"] = risk

    def solve(self, minimize, eps=None, time_limit=600, gap=1e-6):
        """minimize: dict {objective name: weight}; eps: {name: upper bound}.
        self.forbid: variable indices fixed to 0 (e.g. re-inspection options)."""
        c = sum(wt * self.obj[k] for k, wt in minimize.items())
        cons = [LinearConstraint(self.A, self.lo, self.hi)]
        for k, e in (eps or {}).items():
            cons.append(LinearConstraint(self.obj[k][None, :], -np.inf, e))
        ub = np.ones(self.N)
        ub[list(getattr(self, "forbid", []))] = 0
        res = milp(c, constraints=cons, integrality=self.integ, bounds=Bounds(0, ub),
                   options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=False))
        if res.x is None:
            return None, res
        x = np.round(res.x[: self.I.n]).astype(np.int8)
        return x, res


def milp_bi(name, n_eps=60, no_reinsp=False, only_r=None, time_limit=600, no_fes=False):
    I = Instance(name)
    M = MILP(I)
    tag = restrict_tag(no_reinsp, only_r, no_fes)
    M.forbid = forbidden(I, tag)
    print(name, "pairs", len(M.pairs), "vars", M.N, "rows", M.A.shape[0], flush=True)
    t0 = time.time()
    xr, _ = M.solve({"risk": 1.0}, time_limit=time_limit)
    rmin = I.m_risk.energy(xr[None])[0]
    x0, _ = M.solve({"total": 1.0, "risk": 1e-3}, time_limit=time_limit)
    rmax = I.m_risk.energy(x0[None])[0]
    print("risk range", rmin, rmax, f"{time.time() - t0:.1f}s", flush=True)
    eps = np.r_[np.geomspace(rmin * 1.0005, rmax, n_eps)]
    X = [xr, x0]
    gaps = []
    for e in eps:
        t = time.time()
        x1, res1 = M.solve({"total": 1.0}, eps={"risk": e}, time_limit=time_limit)
        if x1 is None:
            continue
        c1 = I.m_total.energy(x1[None])[0]
        x2, res2 = M.solve({"risk": 1.0}, eps={"total": c1 + 1e-6}, time_limit=time_limit)   # second stage
        X.append(x2 if x2 is not None else x1)
        gaps.append(float(getattr(res1, "mip_gap", 0) or 0))
        print(f"  eps={e:.5f} cost={c1:.3f} risk={I.m_risk.energy(X[-1][None])[0]:.5f} {time.time() - t:.1f}s",
              flush=True)
    X = np.array(X)
    A = I.plans(X)
    F = I.F(A, "bi")
    m = nd_mask(F)
    np.savez(os.path.join(OUT, f"{fname(name)}_milp_bi{tag}.npz"), A=A[m], F=F[m], P=rbi.psys_exact(I.tab, A[m]),
             time=time.time() - t0, gaps=np.array(gaps))
    print("done", m.sum(), "points", f"{time.time() - t0:.1f}s")


def milp_tri(name, n1=12, n2=12):
    I = Instance(name)
    M = MILP(I)
    d = np.load(os.path.join(OUT, f"{fname(name)}_milp_bi.npz"))
    t0 = time.time()
    xr, _ = M.solve({"risk": 1.0, "down": 1e-4})
    rmin = I.m_risk.energy(xr[None])[0]
    rmax = d["F"][:, 1].max()
    xd, _ = M.solve({"down": 1.0, "risk": 1e-3})
    X = [xr, xd]
    for e3 in np.geomspace(rmin * 1.0005, rmax, n1):
        xa, _ = M.solve({"down": 1.0, "cost": 1e-4}, eps={"risk": e3})
        xb, _ = M.solve({"cost": 1.0, "down": 1e-4}, eps={"risk": e3})
        if xa is None:
            continue
        dlo, dhi = I.m_down.energy(xa[None])[0], I.m_down.energy(xb[None])[0]
        X += [xa, xb]
        for e2 in np.linspace(dlo, dhi, n2)[1:-1]:
            x, _ = M.solve({"cost": 1.0, "down": 1e-4, "risk": 1e-2}, eps={"risk": e3, "down": e2})
            if x is not None:
                X.append(x)
        print(f"  e3={e3:.5f} {len(X)} pts {time.time() - t0:.0f}s", flush=True)
    A = I.plans(np.array(X))
    F = I.F(A, "tri")
    m = nd_mask(F)
    np.savez(os.path.join(OUT, f"{name}_milp_tri.npz"), A=A[m], F=F[m], time=time.time() - t0)
    print("done", m.sum())


def fill_gaps(name, tag="", rel=0.10, abs_kEUR=3.0, max_iter=4, max_new=12):
    """Fill cost gaps of a saved bi front: min R2 s.t. total cost <= midpoint of each gap
    (then min cost at that risk). Geometric eps levels on R2 miss the flat-in-P, steep-in-cost part."""
    I = Instance(name)
    M = MILP(I)
    M.forbid = forbidden(I, tag)
    fn = os.path.join(OUT, f"{fname(name)}_milp_bi{tag}.npz")
    d = dict(np.load(fn))
    A = d["A"]
    t0 = time.time(); n_new = 0
    for it in range(max_iter):
        F = I.F(A, "bi")
        o = np.argsort(F[:, 0]); F, A = F[o], A[o]
        gaps = [k for k in range(len(F) - 1) if F[k + 1, 0] - F[k, 0] > max(abs_kEUR, rel * F[k + 1, 0])
                and F[k, 1] > 1.01 * F[k + 1, 1]]
        if not gaps:
            break
        gaps = sorted(gaps, key=lambda k: F[k, 0] - F[k + 1, 0])[:max_new]   # widest first
        new = []
        for k in gaps:
            c = 0.5 * (F[k, 0] + F[k + 1, 0])
            x1, _ = M.solve({"risk": 1.0}, eps={"total": c})
            if x1 is None:
                continue
            r1 = I.m_risk.energy(x1[None])[0]
            x2, _ = M.solve({"total": 1.0}, eps={"risk": r1 + 1e-9})
            new.append(I.plans((x2 if x2 is not None else x1)[None])[0])
        if not new:
            break
        A = np.unique(np.vstack([A, np.array(new)]), axis=0)
        n_new += len(new)
        F = I.F(A, "bi"); m = nd_mask(F); A = A[m]
        print(f"  {name}{tag} iter {it}: {len(gaps)} gaps, front {len(A)} pts, {time.time() - t0:.0f}s", flush=True)
    F = I.F(A, "bi")
    d.update(A=A, F=F, P=rbi.psys_exact(I.tab, A), n_fill=n_new, time_fill=time.time() - t0)
    np.savez(fn, **d)
    print("filled", name, tag, n_new, "new points", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "enum":
        enum(sys.argv[2])
    elif sys.argv[1] == "fill":
        rest = sys.argv[3:]
        only = next((int(a[2:]) for a in rest if a.startswith("r=")), None)
        fill_gaps(sys.argv[2], restrict_tag("noreinsp" in rest, only, "nofes" in rest))
    elif sys.argv[1] == "milp":
        if sys.argv[3] == "bi":
            rest = sys.argv[4:]
            milp_bi(sys.argv[2], no_reinsp="noreinsp" in rest,
                    only_r=next((int(a[2:]) for a in rest if a.startswith("r=")), None),
                    n_eps=int(next((a[4:] for a in rest if a.startswith("eps=")), 60)),
                    time_limit=float(next((a[3:] for a in rest if a.startswith("tl=")), 600)),
                    no_fes="nofes" in rest)
        else:
            milp_tri(sys.argv[2])
