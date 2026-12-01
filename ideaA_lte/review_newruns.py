"""Tasks 2 and 3 of the solver review: indicators of the new farm runs (review_runs.py) against the
SAME references as task 1 (review_solvers/farm_ref_<farm>.npz: QUBO-space union front of the
decomposition reference and the existing runs; exact front incl. baselines).

Variants
  NSGA[10]_arch_pop / _arch_archive   NSGA-II as in the paper (random init), final population vs.
                                      unbounded external archive of every evaluated plan
  NSGA[10]_seed_pop / _seed_archive   same, initial population seeded with class-level rule plans
  W57                                 W-QUBO with 57 reads per weight (16 in the paper) -> wall time of PBI
  W16rerun                            one W run with the paper setting, timed under the same load
Tests: rank-sum (and seed-paired signed-rank where the seeds pair) vs. the existing W (20 seeds),
vs. the existing NSGA / NSGA10 (20 seeds, final population) and, for W57, vs. PBI; Holm within each
family; A12 = P(variant better) + 0.5 P(tie).

  python review_newruns.py [F30] [F12] -> summary.json ["task2_<farm>", "task3_<farm>"]
"""
from __future__ import annotations

import glob
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from problem import OUT  # noqa: E402
from review_stats import (RS, FARM_KEYS, compare, farm_indicators, save_summary, describe)  # noqa: E402

ROUT = os.path.join(RS, "runs")
KEYS = ("HV", "IGDp", "eps", "gapq_med", "coverage", "gapq@0.3", "gapx_mean", "gapx@0.1", "gapx@0.3", "gapx@1")


def strict_beats(F, R):
    """Fraction of reference points strictly dominated by some point of F."""
    le = np.all(F[None, :, :] <= R[:, None, :], 2) & np.any(F[None, :, :] < R[:, None, :] - 1e-9 * np.abs(R[:, None, :]), 2)
    return float(le.any(1).mean())


def ind(Fm, A, F, Rq, Fopt, cache):
    A = np.asarray(A).astype(int)
    q = farm_indicators(Fm, A, F, Rq, Fopt, cache)
    q["beats_ref"] = strict_beats(np.asarray(F, float), Rq)
    q["n_front"] = int(len(F))
    return q


def table(per, base, keys=KEYS, paired=()):
    o = {}
    for k in keys:
        hb = dict(FARM_KEYS)[k]
        o[k] = compare({m: per[m][k] for m in [base] + [m for m in per if m != base]}, base=base,
                       higher_better=hb, paired=paired)
    return o


def main(farm):
    from farm_opt import Farm
    Fm = Farm(farm)
    d = np.load(os.path.join(RS, f"farm_ref_{farm}.npz"))
    Rq, Fopt = d["Rq"], d["Fopt"]
    cfn = os.path.join(RS, f"farm_Pcache_{farm}.pkl")
    cache = pickle.load(open(cfn, "rb")) if os.path.exists(cfn) else {}
    per, meta = {}, {}

    def add(lab, A, F, extra=None):
        q = ind(Fm, A, F, Rq, Fopt, cache)
        per.setdefault(lab, {k: [] for k in list(dict(FARM_KEYS)) + ["beats_ref", "n_front"]})
        for k in per[lab]:
            per[lab][k].append(q[k])
        if extra:
            meta.setdefault(lab, {k: [] for k in extra})
            for k, v in extra.items():
                meta[lab][k].append(v)

    for m in ("W", "PBI", "NSGA", "NSGA10"):
        for s in range(20):
            z = np.load(os.path.join(OUT, "farm", f"{farm}_{m}_s{s}.npz"))
            add(m, z["A"], z["F"], dict(time=float(z["time"]), evals=int(z["evals"])))
    for mult in ("", "10"):
        for var in ("arch", "seed"):
            for s in range(5):
                fn = os.path.join(ROUT, f"{farm}_NSGA{mult}_{var}_s{s}.npz")
                if not os.path.exists(fn):
                    continue
                z = np.load(fn)
                ex = dict(time=float(z["time"]), evals=int(z["evals"]), n_seed=int(z["n_seed"]), n_cand=int(z["n_cand"]),
                          n_archive=int(len(z["F_arch"])))
                add(f"NSGA{mult}_{var}_pop", z["A_pop"], z["F_pop"], ex)
                add(f"NSGA{mult}_{var}_archive", z["A_arch"], z["F_arch"], ex)
    for fn in sorted(glob.glob(os.path.join(ROUT, f"{farm}_W*_s*.npz"))):
        z = np.load(fn)
        lab = f"W{int(z['reads'])}" + ("rerun" if int(z["reads"]) == 16 else "")
        add(lab, z["A"], z["F"], dict(time=float(z["time"])))
    for fn in sorted(glob.glob(os.path.join(ROUT, f"{farm}_PBIrerun_s*.npz"))):
        z = np.load(fn)
        add("PBIrerun", z["A"], z["F"], dict(time=float(z["time"])))
    pickle.dump(cache, open(cfn, "wb"))
    summ = {lab: {k: describe(v) for k, v in per[lab].items()} for lab in per}
    for lab in meta:
        for k, v in meta[lab].items():
            summ[lab][k] = describe(v)
    # task 2
    t2 = dict(budgets=dict(NSGA=int(np.median(meta["NSGA"]["evals"])), NSGA10=int(np.median(meta["NSGA10"]["evals"]))),
              encoding_note="integer plan encoding (one gene per tower x detail, 12 options); access and "
              "mobilisation variables derived, so every individual is feasible; mutation = per-gene uniform "
              "reset with rate 1.5/n_genes (unchanged from bench.nsga, already encoding-respecting); "
              "UX crossover; pop 100; rule-plan candidates counted as evaluations",
              summary={k: v for k, v in summ.items() if k.startswith("NSGA") or k == "W"})
    for mult in ("", "10"):
        labs = [f"NSGA{mult}"] + [l for l in per if l.startswith(f"NSGA{mult}_")]
        if len(labs) > 1:
            t2[f"vs_existing_NSGA{mult}"] = table({l: per[l] for l in labs}, f"NSGA{mult}")
            # archive vs final population of the same runs (seed-paired)
            for var in ("arch", "seed"):
                a, b = f"NSGA{mult}_{var}_archive", f"NSGA{mult}_{var}_pop"
                if a in per and b in per:
                    t2[f"archive_vs_pop_NSGA{mult}_{var}"] = table({b: per[b], a: per[a]}, b, paired=(a,))
            t2[f"vs_W_NSGA{mult}"] = table({l: per[l] for l in ["W"] + labs[1:]}, "W")
    save_summary(f"task2_{farm}", t2)
    # task 3
    wl = [l for l in per if l.startswith("W") and l[1:].isdigit()]
    if wl:
        t3 = dict(summary={k: summ[k] for k in ["W", "PBI", "W16rerun", "PBIrerun"] + wl if k in summ},
                  time_ratio_PBI_over_W_existing=float(np.median(meta["PBI"]["time"]) / np.median(meta["W"]["time"])),
                  PBI_time_med_existing=float(np.median(meta["PBI"]["time"])),
                  time_med={l: float(np.median(meta[l]["time"])) for l in wl + ["W16rerun", "PBIrerun"] if l in meta},
                  vs_W=table({l: per[l] for l in ["W"] + wl}, "W", paired=tuple(wl)),
                  vs_PBI=table({l: per[l] for l in ["PBI"] + wl}, "PBI"))
        if "W16rerun" in meta and "PBIrerun" in meta:
            t3["PBIrerun_over_W16rerun_time"] = float(np.median(meta["PBIrerun"]["time"]) / np.median(meta["W16rerun"]["time"]))
        save_summary(f"task3_{farm}", t3)
    for lab in per:
        print(farm, f"{lab:20s}", " ".join(f"{k}={summ[lab][k]['med']}" for k in ("HV", "IGDp", "eps", "gapq_med", "gapx@0.3", "beats_ref")),
              flush=True)


if __name__ == "__main__":
    for farm in (sys.argv[1:] or ["F30", "F12"]):
        main(farm)
