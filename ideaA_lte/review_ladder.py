"""Leave-one-case-out check of the risk-ladder cut points (reviewer request).

For each of the four cases A24u, W24u, B24u, A24L the cut points are refitted on the other three
(same grid and score as guide.fit) and the held-out case is scored: median and 90th percentile of the
regret of the ladder's own front against the best-known front at EQUAL achieved P_sys, and the
1 % check (achieved P, cost vs optimum at that P).  Extra test cases (other towers/scenarios) are
scored with the paper's cuts (3, 1.5, 0.2, 0.05).

  python review_ladder.py loco
  python review_ladder.py test <scenario> [<scenario> ...]
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

from guide import reference, rule_front, curve_regret, ladder
from problem import OUT, Instance
from studies import cost_at

ROUT = os.path.join(OUT, "review")
os.makedirs(ROUT, exist_ok=True)
CASES = ["A24u", "W24u", "B24u", "A24L"]
PAPER_CUTS = (3, 1.5, 0.2, 0.05)
GRID = [c for c in itertools.product((1.5, 2, 3, 4, 6, 10), (0.6, 1, 1.5, 2, 3, 1e9), (0.1, 0.2, 0.3, 0.5, 0.8),
                                     (0.01, 0.03, 0.05, 0.1, 0.2))
        if c[0] > c[2] and (c[1] >= c[0] or c[1] > c[2]) and c[2] > c[3]]


def score(I, Fref, cuts):
    _, F = rule_front(I, cuts, "p0")
    cr = curve_regret(F, Fref)
    A1 = ladder(I.s1[:, 0] / 0.01, cuts)[None]
    f1 = I.F(A1, "bi", "exact")[0]
    return dict(median=float(np.median(cr)), p90=float(np.percentile(cr, 90)), max=float(cr.max()),
                at1_P=float(f1[1]), at1_cost=float(f1[0]), at1_opt=float(cost_at(Fref, f1[1])))


def loco():
    data = {n: (lambda I: (I, reference(I, n)[1]))(Instance(n)) for n in CASES}
    tab = {}
    for n in CASES:
        for c in GRID:
            tab[(n, c)] = score(*data[n], c)["median"]
    out = {}
    for held in CASES:
        train = [n for n in CASES if n != held]
        best = min(GRID, key=lambda c: np.mean([tab[(n, c)] for n in train]))
        out[held] = dict(cuts=list(best), train_mean=float(np.mean([tab[(n, best)] for n in train])),
                         held=score(*data[held], best), paper_cuts=score(*data[held], PAPER_CUTS))
        print(held, best, out[held]["held"], flush=True)
    json.dump(out, open(os.path.join(ROUT, "ladder_loco.json"), "w"), indent=1)


def test(names):
    fn = os.path.join(ROUT, "ladder_test.json")
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    for n in names:
        I = Instance(n)
        out[n] = score(I, reference(I, n)[1], PAPER_CUTS)
        print(n, out[n], flush=True)
        json.dump(out, open(fn, "w"), indent=1)


if __name__ == "__main__":
    {"loco": lambda: loco(), "test": lambda: test(sys.argv[2:])}[sys.argv[1]]()
