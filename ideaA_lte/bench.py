"""Solver benchmark for the life-extension planning QUBO.

  python bench.py run <inst> <form> <method> <s0> <s1>
  python bench.py launch <n_workers>          all jobs (W, PBI, HYB first, then NSGA, NSGA10)

Methods
  W     weighted-sum QUBO, one annealing run per weight vector
  PBI   PBI-QUBO; R2 is quadratic, so d2^2 is linearised about the W optimum of the
        same direction and re-solved sequentially (mooce.scalarize.scalarized_sweep)
  HYB   weight vectors alternate W and PBI
  NSGA  NSGA-II on the integer plan encoding (access variables derived), budget =
        evaluations it can do in the median wall-clock time of W
  NSGA10  ten times that budget
Normalisation uses only extremes known without optimisation:
  ideal  = (0 cost/downtime, R2 of 'insp+Fe-SMA everywhere'),
  nadir  = (cost/downtime of 'insp+Fe-SMA everywhere', R2 of 'do nothing').
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

from problem import OUT, INSTANCES, Instance
from mooce.anneal import anneal
from mooce.pareto import nd_mask
from mooce.scalarize import das_dennis, normalize_models, scalarized_sweep, wsum_model

BOUT = os.path.join(OUT, "bench")
os.makedirs(BOUT, exist_ok=True)
THETA = 5.0
N_READS, N_SWEEPS = 16, 600
P_ACCESS = 2.0
SEEDS = 20
FORMS = ("bi", "tri")
METHODS = ("W", "PBI", "HYB", "NSGA", "NSGA10")


def norm_bounds(I, form):
    A0 = np.zeros((1, I.nd), int)
    A5 = A0 + (I.K - 1)                     # strongest option everywhere
    F0, F5 = I.F_fast(A0, form)[0], I.F_fast(A5, form)[0]
    z_star = np.r_[np.zeros(len(F0) - 1), F5[-1]]
    z_nad = np.r_[F5[:-1], F0[-1]]
    return z_star, z_nad


def weights(form):
    return das_dennis(2, 39) if form == "bi" else das_dennis(3, 8)


def sweep(I, form, method, seed):
    models = I.models(form)
    z_star, z_nad = norm_bounds(I, form)
    W = weights(form)
    pen = I.pen_access * P_ACCESS
    Xs = []
    groups = {"W": [("W", W)], "PBI": [("PBI", W)], "HYB": [("W", W[0::2]), ("PBI", W[1::2])]}[method]
    for k, (meth, Ws) in enumerate(groups):
        r = scalarized_sweep(models, pen, I.struct, Ws, method=meth, z_star=z_star, z_nad=z_nad,
                             theta=THETA, n_reads=N_READS, n_sweeps=N_SWEEPS, seed=seed * 7919 + 101 * k,
                             seq_iters=4, keep_per_weight=N_READS, feasible=I.feasible)
        if len(r["X"]):
            Xs.append(r["X"])
    X = I.repair(np.vstack(Xs))
    A = np.unique(I.plans(X), axis=0)
    F = I.F_fast(A, form)
    m = nd_mask(F)
    return A[m], F[m], 0


def nsga(I, form, evals, seed):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.mutation import Mutation
    from pymoo.core.problem import Problem
    from pymoo.core.sampling import Sampling
    from pymoo.operators.crossover.ux import UX
    from pymoo.optimize import minimize

    nd = I.nd
    M = 2 if form == "bi" else 3

    class Pr(Problem):
        def __init__(self):
            super().__init__(n_var=nd, n_obj=M, xl=0, xu=I.K - 1, vtype=int)

        def _evaluate(self, X, out, *a, **k):
            out["F"] = I.F_fast(np.clip(np.round(X), 0, I.K - 1).astype(int), form)

    class Samp(Sampling):
        def _do(self, problem, n, **kw):
            r = np.random.default_rng(seed)
            return r.integers(0, I.K, (n, nd))

    class Mut(Mutation):
        def _do(self, problem, X, **kw):
            r = np.random.default_rng(int(np.random.randint(1 << 30)))
            X = np.round(X).astype(int)
            msk = r.random(X.shape) < 1.5 / nd
            X[msk] = r.integers(0, I.K, msk.sum())
            return X

    pop = 100
    gens = max(2, int(round(evals / pop)))
    res = minimize(Pr(), NSGA2(pop_size=pop, sampling=Samp(), crossover=UX(), mutation=Mut(),
                               eliminate_duplicates=True), ("n_gen", gens), seed=seed + 1)
    A = np.unique(np.clip(np.round(np.atleast_2d(res.X)), 0, I.K - 1).astype(int), axis=0)
    F = I.F_fast(A, form)
    m = nd_mask(F)
    return A[m], F[m], pop * gens


def nsga_rate(I, form):
    t = time.time()
    _, _, ev = nsga(I, form, 3000, 0)
    return ev / (time.time() - t)


def run(inst, form, method, s0, s1):
    I = Instance(inst)
    for s in range(s0, s1):
        fn = os.path.join(BOUT, f"{inst}_{form}_{method}_s{s}.npz")
        if os.path.exists(fn):
            continue
        t = time.time()
        if method in ("W", "PBI", "HYB"):
            A, F, ev = sweep(I, form, method, s)
        else:
            bfn = os.path.join(BOUT, f"{inst}_{form}_budget.json")
            if not os.path.exists(bfn):
                tw = [float(np.load(os.path.join(BOUT, f"{inst}_{form}_W_s{q}.npz"))["time"]) for q in range(3)]
                rate = nsga_rate(I, form)
                json.dump(dict(t_anneal=float(np.median(tw)), rate=rate, evals=int(np.median(tw) * rate)),
                          open(bfn, "w"))
            b = json.load(open(bfn))
            A, F, ev = nsga(I, form, b["evals"] * (10 if method == "NSGA10" else 1), s)
        np.savez(fn, A=A, F=F, time=time.time() - t, evals=ev)
        print(inst, form, method, s, len(F), f"{time.time() - t:.1f}s", flush=True)


def launch(nw, insts=None):
    jobs = []
    for phase in (("W", "PBI", "HYB"), ("NSGA", "NSGA10")):
        ph = []
        for inst in (insts or INSTANCES):
            for form in FORMS:
                for m in phase:
                    for s0 in range(0, SEEDS, 5):
                        ph.append((inst, form, m, s0, s0 + 5))
        jobs.append(ph)
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    for ph in jobs:
        procs = []
        for j in ph:
            while len([p for p in procs if p.poll() is None]) >= nw:
                time.sleep(2)
            procs.append(subprocess.Popen([sys.executable, __file__, "run", j[0], j[1], j[2], str(j[3]), str(j[4])],
                                          env=env, stdout=open(os.path.join(BOUT, "launch.log"), "a"),
                                          stderr=subprocess.STDOUT))
        for p in procs:
            p.wait()


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    else:
        launch(int(sys.argv[2]), sys.argv[3:] or None)
