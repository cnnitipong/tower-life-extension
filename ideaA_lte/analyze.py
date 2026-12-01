"""Benchmark indicators.

For every instance/form/method/seed: HV ratio and IGD+ in the QUBO objective space
(normalised by the reference front), and, for the bi-objective form, the HV ratio in the
engineering space (total cost, log10 exact P_sys) against the best-known exact-risk front.
Reference fronts: exact enumeration (A8), eps-constraint MILP united with all runs
(24-detail, bi), union of all runs (24-detail, tri; best known only).
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import wilcoxon

import rbi
from bench import BOUT, FORMS, METHODS, SEEDS
from problem import OUT, INSTANCES, Instance
from mooce.pareto import hypervolume, indicator_table, nd_front, nd_mask, normalize


def load(inst, form, method, s):
    d = np.load(os.path.join(BOUT, f"{inst}_{form}_{method}_s{s}.npz"))
    return d["A"], d["F"], float(d["time"]), int(d["evals"])


def reference(I, form):
    if I.name == "A8":
        d = np.load(os.path.join(OUT, "A8_exact.npz"))
        return d[f"F_{form}"], "exact (enumeration)"
    Fs = []
    src = "union of all runs"
    if form == "bi":
        Fs.append(np.load(os.path.join(OUT, f"{I.name}_milp_bi.npz"))["F"])
        src = "MILP eps-constraint + all runs"
    for m in METHODS:
        for s in range(SEEDS):
            Fs.append(load(I.name, form, m, s)[1])
    return nd_front(np.vstack(Fs)), src


def eng_space(I, A):
    F = I.F(A, "bi", "exact")
    return np.column_stack([F[:, 0], np.log10(F[:, 1])])


def main(insts=None, outname="bench_summary.json"):
    out = {}
    for inst in (insts or INSTANCES):
        I = Instance(inst)
        for form in FORMS:
            R, src = reference(I, form)
            per = {m: [] for m in METHODS}
            # engineering reference (bi only): union of every plan seen, exact risk
            if form == "bi":
                As = [load(inst, form, m, s)[0] for m in METHODS for s in range(SEEDS)]
                if inst == "A8":
                    As.append(np.load(os.path.join(OUT, "A8_exact.npz"))["A_true"])
                else:
                    As.append(np.load(os.path.join(OUT, f"{inst}_milp_bi.npz"))["A"])
                Aall = np.unique(np.vstack(As), axis=0)
                E = eng_space(I, Aall)
                Eref = E[nd_mask(E)]
                elo, ehi = Eref.min(0), Eref.max(0)
                eref_pt = np.ones(2) * 1.1
                hv_e_ref = hypervolume(normalize(Eref, elo, ehi), eref_pt)
            for m in METHODS:
                for s in range(SEEDS):
                    A, F, t, ev = load(inst, form, m, s)
                    rows, meta = indicator_table({m: F}, R)
                    r = rows[m]
                    rec = dict(HV_ratio=r["HV_ratio"], IGDp=r["IGDp"], ref_hit=r["ref_hit"], n=len(F), time=t,
                               evals=ev)
                    if form == "bi":
                        Ee = eng_space(I, A)
                        rec["HV_eng_ratio"] = hypervolume(normalize(Ee, elo, ehi), eref_pt) / hv_e_ref
                    per[m].append(rec)
            summ = {}
            for m in METHODS:
                hv = np.array([r["HV_ratio"] for r in per[m]])
                ig = np.array([r["IGDp"] for r in per[m]])
                summ[m] = dict(HV_med=float(np.median(hv)), HV_q25=float(np.quantile(hv, .25)),
                               HV_q75=float(np.quantile(hv, .75)), IGD_med=float(np.median(ig)),
                               hit_med=float(np.median([r["ref_hit"] for r in per[m]])),
                               time_med=float(np.median([r["time"] for r in per[m]])),
                               evals_med=float(np.median([r["evals"] for r in per[m]])))
                if form == "bi":
                    he = np.array([r["HV_eng_ratio"] for r in per[m]])
                    summ[m]["HVeng_med"] = float(np.median(he))
                if m != "W":
                    hw = np.array([r["HV_ratio"] for r in per["W"]])
                    try:
                        summ[m]["p_vs_W"] = float(wilcoxon(hv, hw).pvalue)
                    except ValueError:
                        summ[m]["p_vs_W"] = 1.0
            out[f"{inst}_{form}"] = dict(ref=src, n_ref=len(R), summary=summ)
            print(f"\n{inst} {form}  ref: {src}, {len(R)} pts")
            for m in METHODS:
                s = summ[m]
                print(f"  {m:7s} HV {s['HV_med']:.4f} [{s['HV_q25']:.4f},{s['HV_q75']:.4f}] IGD+ {s['IGD_med']:.4f} "
                      f"hits {s['hit_med']:.0f} t {s['time_med']:.1f}s"
                      + (f" HVeng {s['HVeng_med']:.4f}" if 'HVeng_med' in s else "")
                      + (f" p={s['p_vs_W']:.2g}" if 'p_vs_W' in s else ""), flush=True)
    json.dump(out, open(os.path.join(OUT, outname), "w"), indent=1)


if __name__ == "__main__":
    import sys
    from problem import BENCH_V2
    if sys.argv[1:] == ["v2"]:
        main(BENCH_V2, "bench_summary_v2.json")
    else:
        main()
