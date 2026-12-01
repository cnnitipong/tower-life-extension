"""Reviewer checks that need no new fronts.

  python review_misc.py baseline     industry-type inspection baselines vs the best-known front
  python review_misc.py etc          expected-total-cost optimum on the best-known front
  python review_misc.py hazard       cumulative and annual failure probability over the extension
                                     (no action and the 1 % plan of case A), tables per horizon
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from guide import reference
from problem import OUT, Instance
from studies import cost_at

ROUT = os.path.join(OUT, "review")
os.makedirs(ROUT, exist_ok=True)
CASES = ["A24u", "W24u", "B24u", "A24L"]


def _save(key, val):
    fn = os.path.join(ROUT, "misc.json")
    d = json.load(open(fn)) if os.path.exists(fn) else {}
    d[key] = val
    json.dump(d, open(fn, "w"), indent=1)


def baseline():
    out = {}
    for n in CASES:
        I = Instance(n)
        _, Fref = reference(I, n)
        kind = np.array([d["kind"] for d in I.dets])
        crit = (kind == "door") | (kind == "flange")
        plans = {
            "doors+flanges now": np.where(crit, 1, 0),
            "doors+flanges now and mid-term": np.where(crit, 7, 0),
            "all welds now": np.full(I.nd, 1),
            "all welds now and mid-term": np.full(I.nd, 7),
        }
        r = {}
        for lab, a in plans.items():
            c, p = I.F(a[None], "bi", "exact")[0]
            c0 = cost_at(Fref, p)
            r[lab] = dict(cost=float(c), P=float(p), opt_cost_same_P=float(c0),
                          extra_pct=float(100 * (c - c0) / c0) if c0 > 0 else None)
            print(n, lab, r[lab], flush=True)
        out[n] = r
    _save("baseline", out)


def etc():
    out = {}
    for n in CASES:
        I = Instance(n)
        A, F = reference(I, n)
        r = {}
        for cf in (1000.0, 2000.0, 5000.0, 10000.0):          # kEUR, cost of a tower failure
            k = int(np.argmin(F[:, 0] + cf * F[:, 1]))
            r[str(int(cf))] = dict(cost=float(F[k, 0]), P=float(F[k, 1]), total=float(F[k, 0] + cf * F[k, 1]))
        out[n] = r
        print(n, r, flush=True)
    _save("etc", out)


HORIZONS = (2.5, 5.0, 7.5, 10.0, 12.5, 15.0)


def hazard():
    I15 = Instance("A24u")
    a1 = np.array(json.load(open(os.path.join(os.path.dirname(OUT), "..", "paper_ideaA", "data",
                                              "numbers.json")))["single"]["A24u"]["plan1"]["A"])
    out = {"T": list(HORIZONS), "none": [], "plan1": []}
    for T in HORIZONS:
        name = "A24u" if T == 15.0 else (f"A24u|T_ext={T:g}" + (f"|T1={T:g}" if T <= 7.5 else ""))
        I = I15 if T == 15.0 else Instance(name)
        for lab, a in (("none", np.zeros(I.nd, int)), ("plan1", a1)):
            out[lab].append(float(I.F(a[None], "bi", "exact")[0][1]))
        print(T, out["none"][-1], out["plan1"][-1], flush=True)
        _save("hazard", out)


if __name__ == "__main__":
    {"baseline": baseline, "etc": etc, "hazard": hazard}[sys.argv[1]]()
