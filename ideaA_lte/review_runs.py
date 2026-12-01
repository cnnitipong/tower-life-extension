"""Reviewer runs on the farm QUBO (tasks 2 and 3 of the solver review).

  python review_runs.py nsga <farm> <variant> <mult> <seed>
      variant  arch : NSGA-II exactly as bench.nsga (random integer init, UX crossover,
                      per-gene random reset with rate 1.5/n_genes, pop 100, eliminate_duplicates),
                      plus an unbounded external archive of every non-dominated plan evaluated
               seed : as 'arch', but the initial population holds up to 50 class-level rule plans
                      (chosen by non-dominated sorting from ~350 candidates, all charged to the
                      budget) and random plans for the rest
      mult     1 (budget of NSGA) or 10 (NSGA10); budget from results/ideaA/farm/<farm>_budget.json
  python review_runs.py wlong <farm> <reads> <seed>
      farm_opt.sweep('W') with N_READS = reads (everything else unchanged)
  python review_runs.py pbirerun <farm> <seed>
      farm_opt.sweep('PBI') as in the paper, re-timed under the current machine load

Outputs: results/ideaA/review_solvers/runs/*.npz  (nothing outside that folder is written)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from problem import OUT  # noqa: E402

ROUT = os.path.join(OUT, "review_solvers", "runs")
os.makedirs(ROUT, exist_ok=True)
CUTS = (3, 1.5, 0.2, 0.05)          # risk-ladder cut points used in the paper


def nd2(F):
    """Indices of the non-dominated rows of a 2-column array (minimisation, duplicates once)."""
    o = np.lexsort((F[:, 1], F[:, 0]))
    f1 = F[o, 1]
    cm = np.minimum.accumulate(f1)
    keep = np.r_[True, f1[1:] < cm[:-1]]
    return o[keep]


class Archive:
    def __init__(self):
        self.A = None
        self.F = None
        self.n_eval = 0

    def add(self, A, F):
        self.n_eval += len(A)
        if self.A is None:
            k = nd2(F)
            self.A, self.F = A[k].copy(), F[k].copy()
            return
        # cheap pre-filter: new points weakly dominated by the archive are dropped
        o = np.argsort(self.F[:, 0])
        f0, f1 = self.F[o, 0], self.F[o, 1]
        j = np.searchsorted(f0, F[:, 0], side="right") - 1
        dom = (j >= 0) & (f1[np.maximum(j, 0)] <= F[:, 1])
        if dom.all():
            return
        A2 = np.vstack([self.A, A[~dom]]); F2 = np.vstack([self.F, F[~dom]])
        k = nd2(F2)
        self.A, self.F = A2[k], F2[k]


from numba import njit  # noqa: E402


@njit(cache=False)
def _risk_kernel(B, s1, S2p, ii, jj, K):
    n, nd = B.shape
    out = np.zeros(n)
    KK = K * K
    for r in range(n):
        v = 0.0
        for i in range(nd):
            v += s1[i, B[r, i]]
        for p in range(ii.shape[0]):
            v -= S2p[p * KK + B[r, ii[p]] * K + B[r, jj[p]]]
        out[r] = v
    return out


class FastFarmF:
    """Vectorised equivalent of farm_opt.Farm.F_fast (same numbers, checked with allclose at start):
    pairwise R2 terms gathered in one fancy-indexing call per class instead of a Python loop."""

    def __init__(self, Fm):
        from farm_opt import MOB_COST
        self.Fm, self.mobc = Fm, MOB_COST
        I0 = Fm.I[Fm.members[0]]
        self.ii, self.jj = [np.ascontiguousarray(x, dtype=np.int64) for x in np.triu_indices(Fm.nd, 1)]
        self.cls = {}
        for k in np.unique(Fm.members):
            I = Fm.I[k]
            secs = np.array([d["sec"] for d in I.dets])
            K = I.K
            S2p = np.ascontiguousarray(I.s2[self.ii, :, self.jj, :]).ravel()     # pair x a x b, flat
            self.cls[int(k)] = dict(I=I, towers=np.flatnonzero(Fm.members == k), secs=secs, S2p=S2p,
                                    base=(np.arange(len(self.ii)) * K * K)[None, :], K=K)

    def __call__(self, A):
        Fm = self.Fm
        A = np.atleast_2d(A).astype(np.int64)
        n = len(A)
        cost = np.zeros(n); risk = np.zeros(n)
        rows = np.arange(Fm.nd)
        B3 = A.reshape(n, Fm.T, Fm.nd)
        for k, c in self.cls.items():
            I = c["I"]
            B = B3[:, c["towers"], :].reshape(-1, Fm.nd)            # (n * n_k) x nd
            cc = I.c[rows, B].sum(1); hh = I.h[rows, B].sum(1)
            for key, ymap in I.ykey.items():
                for z in ymap:
                    m = c["secs"] == z
                    Bm = B[:, m]
                    if key == "I":
                        on = ((Bm % 6) > 0).any(1)
                    elif key == "E":
                        on = np.isin(Bm % 6, (4, 5)).any(1)
                    else:
                        on = (Bm // 6 == int(key[3:])).any(1)
                    cc = cc + on * I.ycost[key][z]; hh = hh + on * I.yh[key][z]
            r = _risk_kernel(np.ascontiguousarray(B), np.ascontiguousarray(I.s1), c["S2p"], self.ii, self.jj, c["K"])
            nk = len(c["towers"])
            cost += (cc + I.lp * hh).reshape(n, nk).sum(1)
            risk += r.reshape(n, nk).sum(1)
        b, rr = A % 6, A // 6
        need = np.column_stack([(b > 0).any(1), np.isin(b, (4, 5)).any(1), (rr > 0).any(1)])
        return np.column_stack([cost + need @ self.mobc, risk])


def farm_rule_candidates(Fm):
    """Class-level rule plans for a farm: every rule family of studies.rule_plans applied with the
    same k on every tower (per-class detail ranking), and the paper's risk ladder with one
    tower-level target for all towers (class-specific p0)."""
    from guide import ladder
    from studies import rule_plans
    R = {c["k"]: rule_plans(Fm.I[c["k"]]) for c in Fm.info}
    labs = list(R[Fm.info[0]["k"]])
    P = []
    for lab in labs:
        nrow = len(R[Fm.info[0]["k"]][lab])
        for j in range(nrow):
            P.append(np.concatenate([R[Fm.members[t]][lab][j] for t in range(Fm.T)]))
    for tgt in np.geomspace(0.0015, 0.1, 40):
        P.append(np.concatenate([ladder(Fm.I[Fm.members[t]].s1[:, 0] / tgt, CUTS) for t in range(Fm.T)]))
    # doors + flanges inspected now (and with mid-term re-inspection)
    kind = np.array([d["kind"] for d in Fm.I[0].dets])
    df = np.isin(kind, ("door", "flange"))
    for v in (1, 7, 5, 11):
        P.append(np.tile(np.where(df, v, 0), Fm.T))
    return np.unique(np.array(P), axis=0)


def pick_initial(A, F, n):
    """Up to n rows by non-dominated sorting (last front thinned evenly along cost)."""
    idx = np.arange(len(A))
    out = []
    while len(out) < n and len(idx):
        k = idx[nd2(F[idx])]
        if len(out) + len(k) <= n:
            out += list(k)
        else:
            k = k[np.argsort(F[k, 0])]
            sel = np.unique(np.linspace(0, len(k) - 1, n - len(out)).round().astype(int))
            out += list(k[sel])
        idx = np.setdiff1d(idx, k)
    return np.array(out)


def nsga_run(Fm, evals, seed, variant):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.mutation import Mutation
    from pymoo.core.problem import Problem
    from pymoo.core.sampling import Sampling
    from pymoo.operators.crossover.ux import UX
    from pymoo.optimize import minimize

    nd, K = Fm.T * Fm.nd, Fm.K
    fast = FastFarmF(Fm)
    Xt = np.random.default_rng(99).integers(0, K, (64, nd))
    assert np.allclose(fast(Xt), Fm.F_fast(Xt), rtol=1e-10, atol=1e-10)
    np.random.seed(seed + 12345)             # pymoo 0.6.2 does not seed the global RNG used by Mut
    arch = Archive()
    n_seed, n_cand = 0, 0
    seeds = None
    if variant == "seed":
        C = farm_rule_candidates(Fm)
        FC = fast(C)
        arch.add(C, FC)                      # candidate evaluations are charged to the budget
        n_cand = len(C)
        seeds = C[pick_initial(C, FC, 50)]
        n_seed = len(seeds)

    class Pr(Problem):
        def __init__(self):
            super().__init__(n_var=nd, n_obj=2, xl=0, xu=K - 1, vtype=int)

        def _evaluate(self, X, out, *a, **k):
            A = np.clip(np.round(X), 0, K - 1).astype(int)
            G = fast(A)
            arch.add(A, G)
            out["F"] = G

    class Samp(Sampling):
        def _do(self, problem, n, **kw):
            r = np.random.default_rng(seed)
            X = r.integers(0, K, (n, nd))
            if seeds is not None:
                X[:len(seeds)] = seeds
            return X

    class Mut(Mutation):                     # identical to bench.nsga
        def _do(self, problem, X, **kw):
            r = np.random.default_rng(int(np.random.randint(1 << 30)))
            X = np.round(X).astype(int)
            msk = r.random(X.shape) < 1.5 / nd
            X[msk] = r.integers(0, K, msk.sum())
            return X

    pop = 100
    gens = max(2, int(round((evals - n_cand) / pop)))
    res = minimize(Pr(), NSGA2(pop_size=pop, sampling=Samp(), crossover=UX(), mutation=Mut(),
                               eliminate_duplicates=True), ("n_gen", gens), seed=seed + 1)
    A = np.unique(np.clip(np.round(np.atleast_2d(res.X)), 0, K - 1).astype(int), axis=0)
    G = Fm.F_fast(A)
    k = nd2(G)
    return dict(A_pop=A[k], F_pop=G[k], A_arch=arch.A.astype(np.int8), F_arch=arch.F, evals=arch.n_eval,
                gens=gens, n_seed=n_seed, n_cand=n_cand)


def main():
    import farm_opt
    cmd, farm = sys.argv[1], sys.argv[2]
    Fm = farm_opt.Farm(farm)
    if cmd == "nsga":
        variant, mult, seed = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        fn = os.path.join(ROUT, f"{farm}_NSGA{'' if mult == 1 else mult}_{variant}_s{seed}.npz")
        if os.path.exists(fn):
            return
        b = json.load(open(os.path.join(OUT, "farm", f"{farm}_budget.json")))
        t = time.time()
        r = nsga_run(Fm, b["evals"] * mult, seed, variant)
        r["time"] = time.time() - t
        r["budget"] = b["evals"] * mult
        np.savez(fn, **r)
        print(farm, variant, mult, seed, "pop", len(r["F_pop"]), "arch", len(r["F_arch"]), "evals", r["evals"],
              f"{r['time']:.0f}s", flush=True)
    elif cmd == "wlong":
        reads, seed = int(sys.argv[3]), int(sys.argv[4])
        fn = os.path.join(ROUT, f"{farm}_W{reads}_s{seed}.npz")
        if os.path.exists(fn):
            return
        farm_opt.N_READS = reads             # module global read by farm_opt.sweep (file unchanged)
        t = time.time()
        A, G = farm_opt.sweep(Fm, "W", seed)
        np.savez(fn, A=A, F=G, time=time.time() - t, reads=reads)
        print(farm, "W", reads, seed, len(G), f"{time.time() - t:.0f}s", flush=True)
    elif cmd == "pbirerun":
        # timing reference: farm_opt.sweep('PBI') unchanged, run under the same machine load as wlong
        seed = int(sys.argv[3])
        fn = os.path.join(ROUT, f"{farm}_PBIrerun_s{seed}.npz")
        if os.path.exists(fn):
            return
        t = time.time()
        A, G = farm_opt.sweep(Fm, "PBI", seed)
        np.savez(fn, A=A, F=G, time=time.time() - t, reads=16)
        print(farm, "PBIrerun", seed, len(G), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
