"""Joint uncertainty of the indicative inputs (reviewer request): costs, detection, retrofit
performance and Fe-SMA debonding varied together by Latin hypercube sampling, case A.

Per sample: optimized cost at P_sys <= 1 % (exact) with and without mid-term re-inspection
(epsilon-constraint MILP on R2 at several levels, exact re-evaluation, cheapest feasible plan),
the nominal 1 % plan of case A re-evaluated under the sample (cost, P_sys), and the risk-ladder
plan for the halved target (cost, P_sys, regret against the sample's optimized front).

  python review_joint.py sample 40           -> results/ideaA/review/joint_samples.json
  python review_joint.py run <i0> <i1>       -> results/ideaA/review/joint/<i>.json
  python review_joint.py summary
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from exact import MILP, forbidden, restrict_tag
from guide import ladder
from problem import OUT, Instance

R = os.path.join(OUT, "review")
JD = os.path.join(R, "joint")
os.makedirs(JD, exist_ok=True)
# name: (low, high, log-scale)
PAR = dict(c_insp=(0.5, 2.0, True), c_hfmi=(0.5, 2.0, True), c_fes=(0.5, 2.0, True), c_int=(0.5, 2.0, True),
           c_ext=(0.5, 2.0, True), c_reinsp=(0.6, 1.2, False), c_lp=(0.06, 0.24, True),
           pod_x0=(0.5, 1.6, True), pod_b=(1.0, 2.5, False), p_db=(0.01, 0.15, True),
           r_F=(0.45, 0.75, False), r_H=(0.60, 0.85, False))
CUTS = (3, 1.5, 0.2, 0.05)
EPS = np.geomspace(0.004, 0.0115, 9)


def sample(n, seed=2026):
    rng = np.random.default_rng(seed)
    k = len(PAR)
    U = (np.argsort(rng.random((n, k)), axis=0) + rng.random((n, k))) / n      # Latin hypercube
    out = []
    for r in range(n):
        s = {}
        for j, (nm, (lo, hi, lg)) in enumerate(PAR.items()):
            s[nm] = float(np.exp(np.log(lo) + U[r, j] * np.log(hi / lo))) if lg else float(lo + U[r, j] * (hi - lo))
        out.append(s)
    json.dump(out, open(os.path.join(R, "joint_samples.json"), "w"), indent=1)
    print(len(out), "samples")


def name_of(s):
    return "A24u|" + "|".join(f"{k}={v:.4g}" for k, v in s.items())


def best_at_1pct(I, M, tl=300):
    plans = []
    for e in EPS:
        x, res = M.solve({"total": 1.0}, eps={"risk": e}, time_limit=tl)
        if x is not None:
            plans.append(I.plans(x[None])[0])
    if not plans:
        return None, None
    A = np.unique(np.array(plans), axis=0)
    F = I.F(A, "bi", "exact")
    ok = F[:, 1] <= 0.01
    if not ok.any():
        return None, F
    k = int(np.argmin(np.where(ok, F[:, 0], np.inf)))
    return A[k], F[k]


def run(i0, i1):
    S = json.load(open(os.path.join(R, "joint_samples.json")))
    nom = json.load(open(os.path.join(os.path.dirname(os.path.dirname(OUT)), "paper_ideaA", "data", "numbers.json")))
    A_nom = np.array(nom["single"]["A24u"]["plan1"]["A"])
    for i in range(i0, min(i1, len(S))):
        fo = os.path.join(JD, f"{i:03d}.json")
        if os.path.exists(fo):
            continue
        t0 = time.time()
        s = S[i]
        I = Instance(name_of(s))
        M = MILP(I)
        A1, F1 = best_at_1pct(I, M)
        M.forbid = forbidden(I, restrict_tag(no_reinsp=True))
        A1n, F1n = best_at_1pct(I, M)
        Fnom = I.F(A_nom[None], "bi", "exact")[0]
        p0 = I.s1[:, 0]
        Al = ladder(p0 / 0.005, CUTS)
        Fl = I.F(Al[None], "bi", "exact")[0]
        mix = lambda a: dict(fesma=int(np.isin(a % 6, (4, 5)).sum()), hfmi=int(np.isin(a % 6, (2, 3)).sum()),
                             none=int((a == 0).sum()), reinsp=int((a >= 6).sum()))       # noqa: E731
        out = dict(i=i, sample=s, P_none=float(I.F(np.zeros((1, I.nd), int), "bi", "exact")[0, 1]),
                   opt=None if A1 is None else dict(cost=float(F1[0]), P=float(F1[1]), **mix(A1)),
                   opt_noreinsp=None if A1n is None else dict(cost=float(F1n[0]), P=float(F1n[1])),
                   nominal_plan=dict(cost=float(Fnom[0]), P=float(Fnom[1])),
                   ladder=dict(cost=float(Fl[0]), P=float(Fl[1]), **mix(Al)), time=time.time() - t0)
        json.dump(out, open(fo, "w"), indent=1)
        print(i, {k: v for k, v in out.items() if k not in ("sample",)}, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sample":
        sample(int(sys.argv[2]))
    elif cmd == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
