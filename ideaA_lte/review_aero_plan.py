"""Reviewer check: do the plans still hold when the spectral damage sums are replaced by the OpenFAST ones?

For each case the nominal 1 % plan of the paper is re-evaluated (exact P_sys) with the OpenFAST
damage per detail (tower design kept, i.e. kappa unchanged), and the plan is re-optimised at 1 %.
Variants (problem.py key 'aero'): 1 = OpenFAST ratio per detail, 3 = the same but never below the
spectral value (upper tower only raised), 2 = site A in a permanent 7 D wake.

  python review_aero_plan.py [case ...]   -> results/ideaA/review/aero_plan.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from exact import MILP
from problem import OUT, Instance
from review_joint import best_at_1pct

NUM = json.load(open(os.path.join(os.path.dirname(os.path.dirname(OUT)), "paper_ideaA", "data", "numbers.json")))
FO = os.path.join(OUT, "review", "aero_plan.json")
CASES = [("A24u", 1), ("A24u", 3), ("A24u", 2), ("W24u", 1), ("W24u", 3), ("B24u", 1), ("B24u", 3)]


def mix(a):
    return dict(fesma=int(np.isin(a % 6, (4, 5)).sum()), hfmi=int(np.isin(a % 6, (2, 3)).sum()),
                none=int((a == 0).sum()), reinsp=int((a >= 6).sum()))


def check(base, v):
    t0 = time.time()
    I0 = Instance(base)
    I = Instance(f"{base}|aero={v}")
    A = np.array(NUM["single"][base]["plan1"]["A"])
    F0 = I0.F(A[None], "bi", "exact")[0]
    F = I.F(A[None], "bi", "exact")[0]
    p0 = I.s1[:, 0]; p00 = I0.s1[:, 0]
    z = np.array([d["z"] for d in I.dets])
    up = z > 45
    idle_up = up & (A == 0)
    A1, F1 = best_at_1pct(I, MILP(I))
    out = dict(case=base, variant=v,
               P_none_spectral=float(I0.F(np.zeros((1, I.nd), int), "bi", "exact")[0, 1]),
               P_none_aero=float(I.F(np.zeros((1, I.nd), int), "bi", "exact")[0, 1]),
               nominal=dict(cost=float(F0[0]), P_spectral=float(F0[1]), P_aero=float(F[1])),
               upper_no_action_p0_spectral=float(p00[idle_up].sum()), upper_no_action_p0_aero=float(p0[idle_up].sum()),
               upper_max_p0_aero=dict(z=float(z[up][np.argmax(p0[up])]), p=float(p0[up].max())),
               reopt=None if A1 is None else dict(cost=float(F1[0]), P=float(F1[1]), **mix(A1),
                                                   upper_actions=int((A1[up] > 0).sum()), A=A1.tolist()),
               nominal_cost_paper=NUM["single"][base]["plan1"]["cost"], time=time.time() - t0)
    print(json.dumps({k: v for k, v in out.items() if k != "reopt"}), out["reopt"] and
          {k: v for k, v in out["reopt"].items() if k != "A"}, flush=True)
    return out


if __name__ == "__main__":
    sel = sys.argv[1:]
    res = json.load(open(FO)) if os.path.exists(FO) else {}
    for base, v in CASES:
        key = f"{base}|aero={v}"
        if (sel and base not in sel) or key in res:
            continue
        res[key] = check(base, v)
        json.dump(res, open(FO, "w"), indent=1)
