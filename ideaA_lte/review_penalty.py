"""Task 4 of the solver review: penalty-only weighted-sum QUBO on A24u, no repair.

The bi-objective W-QUBO of bench.py (normalised total cost and R2, access penalty
P_ACCESS * pen_access with P_ACCESS = 2) is annealed for 10 weight vectors (das_dennis(2, 9)) and the
RAW samples are inspected: no feasibility filter, no repair, no re-encoding.  The only
post-processing inside the annealer is its greedy descent (greedy_passes=50) on the same energy.
Two encodings:
  native   one-hot per detail enforced by the annealer's one-hot moves (as in every run of the
           paper); only the access constraints x[i,a] <= y are penalties
  penalty  plain single-bit-flip SA, one-hot ALSO as a penalty P_oh * sum_i (sum_a x[i,a] - 1)^2
           with P_oh = the access penalty weight (no native constraint handling at all)
Penalty weight factor f in {0.5, 1, 2} times the current weight (applied to both penalties).
5 seeds x 64 reads x 600 sweeps per weight vector.
Reported: fraction of raw samples violating one-hot, access, either; per weight vector; and the
HV ratio (QUBO space, analyze.reference) of the raw feasible samples vs. the same samples after
the usual repair (access variables re-derived from the detail choices).

  python review_penalty.py    -> summary.json ["task4_penalty_A24u"]
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from problem import Instance  # noqa: E402
from bench import norm_bounds, P_ACCESS  # noqa: E402
from mooce.anneal import VarStructure, anneal  # noqa: E402
from mooce.pareto import nd_front, normalize, hypervolume  # noqa: E402
from mooce.qubo import onehot_penalty  # noqa: E402
from mooce.scalarize import das_dennis, normalize_models, wsum_model  # noqa: E402
from review_stats import save_summary  # noqa: E402

READS, SWEEPS, SEEDS = 64, 600, 5


def main(factors=(0.5, 1.0, 2.0), key_out="task4_penalty_A24u"):
    import analyze
    I = Instance("A24u")
    models = I.models("bi")
    zs, zn = norm_bounds(I, "bi")
    nm = normalize_models(models, zs, zn)
    W = das_dennis(2, 9)
    R, _ = analyze.reference(I, "bi")
    lo, hi = R.min(0), R.max(0)
    hv_ref = hypervolume(normalize(R, lo, hi), np.ones(2) * 1.1)
    groups = I.struct.groups
    out = dict(instance="A24u", weights=W.tolist(), reads=READS, sweeps=SWEEPS, seeds=SEEDS,
               current_penalty_weight=P_ACCESS, note="weights on normalised objectives; P multiplies pen_access "
               "(sum x(1-y), 1 per violated access link) and, in the 'penalty' encoding, the one-hot square penalty")
    for enc in ("native", "penalty"):
        st = I.struct if enc == "native" else VarStructure(I.n)
        for f in factors:
            P = P_ACCESS * f
            rows, Xall = [], []
            for wi, w in enumerate(W):
                H = wsum_model(nm, w).iadd(I.pen_access, P)
                if enc == "penalty":
                    H = H.iadd(onehot_penalty(I.n, groups, 1.0), P)
                Xs = [anneal(H, st, n_reads=READS, n_sweeps=SWEEPS, seed=1000 * s + 31 * wi)[0] for s in range(SEEDS)]
                X = np.vstack(Xs)
                oh = I.struct.is_feasible(X)
                acc = I.pen_access.energy(X) < 0.5
                rows.append(dict(w=w.tolist(), n=int(len(X)), onehot_viol=float(1 - oh.mean()),
                                 access_viol=float(1 - acc.mean()), any_viol=float(1 - (oh & acc).mean()),
                                 access_viol_given_onehot=float(1 - acc[oh].mean()) if oh.any() else None))
                Xall.append(X)
            X = np.vstack(Xall)
            oh = I.struct.is_feasible(X); acc = I.pen_access.energy(X) < 0.5
            ok = oh & acc
            Fraw = np.column_stack([m.energy(X[ok]) for m in models]) if ok.any() else np.zeros((0, 2))
            hv_raw = hypervolume(normalize(nd_front(Fraw), lo, hi), np.ones(2) * 1.1) / hv_ref if len(Fraw) else 0.0
            Xr = I.repair(X)            # one-hot-feasible samples, access re-derived
            Frep = I.F_fast(I.plans(Xr), "bi") if len(Xr) else np.zeros((0, 2))
            hv_rep = hypervolume(normalize(nd_front(Frep), lo, hi), np.ones(2) * 1.1) / hv_ref if len(Frep) else 0.0
            key = f"{enc}_P{f:g}x"
            out[key] = dict(penalty_weight=P, n_samples=int(len(X)), onehot_viol=float(1 - oh.mean()),
                            access_viol=float(1 - acc.mean()), any_viol=float(1 - ok.mean()),
                            weights_with_any_violation=int(sum(r["any_viol"] > 0 for r in rows)),
                            HV_raw_feasible_only=float(hv_raw), HV_after_repair=float(hv_rep),
                            n_distinct_feasible_plans=int(len(np.unique(I.plans(X[ok]), axis=0))) if ok.any() else 0,
                            per_weight=rows)
            print(key, {k: v for k, v in out[key].items() if k != "per_weight"}, flush=True)
    save_summary(key_out, out)


if __name__ == "__main__":
    # python review_penalty.py low  -> extra sweep of weak penalties (where violations start)
    if sys.argv[1:] == ["low"]:
        main((0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25), "task4_penalty_A24u_low_sweep")
    else:
        main()
