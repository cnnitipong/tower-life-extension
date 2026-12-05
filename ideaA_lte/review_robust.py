"""Robust plan under the joint uncertainty of the indicative inputs (second review round).

Candidates: every plan of the best-known nominal front of case A (MILP fronts with and without
re-inspection, gap filling) plus risk-ladder plans for targets 0.1-2 %. Each candidate is evaluated
(exact P_sys and cost) in the 40 joint Latin hypercube samples of review_joint.py. A plan is robust
at level q if P_sys <= 1 % in at least a share q of the samples; reported: the cheapest robust plan
(nominal cost, median and 95th percentile cost over the samples, its nominal P_sys and option mix)
for q = 0.5, 0.8, 0.9, 0.95 and 1.

  python review_robust.py   -> results/ideaA/review/robust.json
"""
from __future__ import annotations

import json
import os

import numpy as np

from problem import OUT, Instance, fname
from review_joint import R, name_of, ladder, CUTS

FO = os.path.join(R, "robust.json")


def candidates(I):
    A = [np.load(os.path.join(OUT, f"{fname('A24u')}_milp_bi.npz"))["A"]]
    fn = os.path.join(OUT, f"{fname('A24u')}_milp_bi_noreinsp.npz")
    if os.path.exists(fn):
        A.append(np.load(fn)["A"])
    p0 = I.s1[:, 0]
    A.append(np.array([ladder(p0 / t, CUTS) for t in np.geomspace(0.001, 0.02, 40)]))
    nom = json.load(open(os.path.join(os.path.dirname(os.path.dirname(OUT)), "paper_ideaA", "data", "numbers.json")))
    A.append(np.array(nom["single"]["A24u"]["plan1"]["A"])[None])
    return np.unique(np.vstack(A), axis=0)


def main():
    I0 = Instance("A24u")
    A = candidates(I0)
    F0 = I0.F(A, "bi", "exact")
    S = json.load(open(os.path.join(R, "joint_samples.json")))
    C = np.zeros((len(S), len(A))); P = np.zeros_like(C)
    for k, s in enumerate(S):
        F = Instance(name_of(s)).F(A, "bi", "exact")
        C[k], P[k] = F[:, 0], F[:, 1]
        print(k, flush=True)
    share = (P <= 0.01).mean(0)
    mix = lambda a: dict(fesma=int(np.isin(a % 6, (4, 5)).sum()), hfmi=int(np.isin(a % 6, (2, 3)).sum()),
                         none=int((a == 0).sum()), reinsp=int((a >= 6).sum()))   # noqa: E731
    nom = F0[:, 1] <= 0.01
    jn = int(np.argmin(np.where(nom, F0[:, 0], np.inf)))
    out = dict(n_candidates=int(len(A)), n_samples=len(S),
               nominal=dict(cost=float(F0[jn, 0]), P=float(F0[jn, 1]), share_ok=float(share[jn]),
                            cost_med=float(np.median(C[:, jn]))), robust={})
    for q in (0.5, 0.8, 0.9, 0.95, 1.0):
        ok = share >= q - 1e-9
        if not ok.any():
            out["robust"][f"{q:g}"] = None
            continue
        j = int(np.argmin(np.where(ok, np.median(C, 0), np.inf)))        # cheapest in median cost
        out["robust"][f"{q:g}"] = dict(cost_nominal=float(F0[j, 0]), P_nominal=float(F0[j, 1]),
                                       cost_med=float(np.median(C[:, j])), cost_p95=float(np.percentile(C[:, j], 95)),
                                       P_med=float(np.median(P[:, j])), P_max=float(P[:, j].max()),
                                       share_ok=float(share[j]), extra_vs_nominal_pct=float(100 * (np.median(C[:, j]) / np.median(C[:, jn]) - 1)),
                                       **mix(A[j]), A=A[j].tolist())
    json.dump(out, open(FO, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "robust"}),
          {q: (v and {kk: vv for kk, vv in v.items() if kk != "A"}) for q, v in out["robust"].items()})


if __name__ == "__main__":
    main()
