"""Task 1 of the solver review: statistics on the EXISTING per-seed runs.

Single tower (bench.py runs, bi-objective form; A8u, A24u, W24u, B24u, A24L; 20 seeds each;
methods W, PBI, HYB, NSGA, NSGA10):
  QUBO space (total cost, R2), reference = analyze.reference (MILP eps-constraint front united with
  every run), normalised by the reference extremes: HV ratio (ref point 1.1, as analyze.py),
  IGD+, additive epsilon indicator.
  Engineering space (total cost, exact P_sys): cost gap at P <= 0.5 %, 1 %, 2 % against the
  best-known exact front FB of paper_numbers.single (MILP fronts + rule/ladder plans + every
  benchmark plan, exact risk); HV ratio in (cost, log10 P) as analyze.py.
Farms F12, F30 (farm_opt.py runs; W, PBI, NSGA, NSGA10; 20 seeds):
  QUBO space (farm cost, R2_farm), reference = ND union of the decomposition reference and every
  run (as farm_opt.analyze): HV ratio, IGD+, additive epsilon, median surrogate cost gap over the
  union front points (farm_opt.analyze 'gap_med') with coverage, surrogate cost gap at
  R2_farm <= 0.1 / 0.3 / 1.0.
  Exact space (farm cost, E[N] = sum of exact tower P): cost gap at E[N] <= 0.1 / 0.3 / 1.0 against
  the exact front of all plans incl. the engineering baselines (farm_opt.analyze 'eng_gap_at_EN').
Tests, method vs W: two-sided Mann-Whitney rank-sum on the 20 per-seed values; Wilcoxon
signed-rank on seed-paired differences as well (meaningful for PBI: its first anneal per weight is
the W anneal with the same seed); Holm correction over the methods compared with W within one
instance and indicator; Vargha-Delaney A12 = P(method better than W) + 0.5 P(tie).

  python review_stats.py            -> results/ideaA/review_solvers/summary.json ["task1_*"],
                                       results/ideaA/review_solvers/farm_ref_<farm>.npz (reused later)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from problem import OUT, BENCH_V2, Instance  # noqa: E402
from mooce.pareto import hypervolume, igd_plus, nd_front, nd_mask, normalize  # noqa: E402

RS = os.path.join(OUT, "review_solvers")
os.makedirs(RS, exist_ok=True)
SUMMARY = os.path.join(RS, "summary.json")
BIG = 1e9            # stands in for "target not reached" (inf) in rank tests


# ------------------------------------------------------------------ indicators
def eps_add(F, R):
    """Additive epsilon indicator I_eps+(F, R): smallest e such that every r in R is weakly
    dominated by some f - e (normalised space; 0 = F covers R)."""
    F = np.asarray(F, float); R = np.asarray(R, float)
    if len(F) == 0:
        return np.inf
    return float(np.max(np.min(np.max(F[None, :, :] - R[:, None, :], axis=2), axis=1)))


def cost_at(F, p):
    ok = F[:, 1] <= p * (1 + 1e-9)
    return float(F[ok, 0].min()) if ok.any() else np.inf


def gap(F, Fref, p):
    c, c0 = cost_at(F, p), cost_at(Fref, p)
    return 100 * (c - c0) / c0 if np.isfinite(c) and np.isfinite(c0) and c0 > 0 else (np.inf if np.isfinite(c0) else np.nan)


def qspace(F, R, lo, hi):
    Rn = normalize(R, lo, hi); Fn = normalize(nd_front(F), lo, hi)
    ref = np.ones(2) * 1.1
    return dict(HV=hypervolume(Fn, ref) / hypervolume(Rn, ref), IGDp=igd_plus(Fn, Rn), eps=eps_add(Fn, Rn))


# ------------------------------------------------------------------ statistics
def a12(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    gt = (x[:, None] > y[None, :]).sum(); eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(x) * len(y)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def describe(v):
    v = np.asarray(v, float)
    fin = np.isfinite(v)
    if not fin.any():
        return dict(n=int(len(v)), n_finite=0, med=None, q25=None, q75=None)
    w = np.where(fin, v, BIG)
    q = np.percentile(w, [25, 50, 75])
    f = lambda z: None if z >= BIG / 10 else float(z)
    return dict(n=int(len(v)), n_finite=int(fin.sum()), med=f(q[1]), q25=f(q[0]), q75=f(q[2]),
                iqr=(float(q[2] - q[0]) if q[2] < BIG / 10 else None), min=f(w.min()), max=f(w.max()))


def compare(vals, base="W", higher_better=True, paired=()):
    """vals: method -> per-seed list (same seed order). Returns per-method dicts with p-values."""
    out = {m: dict(describe(v)) for m, v in vals.items()}
    others = [m for m in vals if m != base]
    xb = np.where(np.isfinite(vals[base]), vals[base], BIG if not higher_better else -BIG)
    p_rs, p_sr = [], []
    for m in others:
        x = np.where(np.isfinite(vals[m]), vals[m], BIG if not higher_better else -BIG)
        try:
            p = mannwhitneyu(x, xb, alternative="two-sided").pvalue
        except ValueError:
            p = 1.0
        p_rs.append(float(p) if np.isfinite(p) else 1.0)
        # signed-rank on seed pairs: equal-length samples, or (for methods flagged as paired) the first
        # len(x) seeds of the base, which use the same seeds
        nn = min(len(x), len(xb))
        if len(x) == len(xb) or m in paired:
            d = np.asarray(x[:nn]) - np.asarray(xb[:nn])
            try:
                p2 = wilcoxon(x[:nn], xb[:nn], zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
            except ValueError:
                p2 = 1.0
            p_sr.append(float(p2))
        else:
            p_sr.append(np.nan)
        s = 1 if higher_better else -1
        out[m]["A12_better_than_" + base] = a12(s * x, s * xb)
        out[m]["median_diff_vs_" + base] = float(np.median(x) - np.median(xb)) if abs(np.median(x)) < BIG / 10 \
            and abs(np.median(xb)) < BIG / 10 else None
        out[m]["seed_paired_by_construction"] = m in paired
    ha = holm(p_rs)
    psr = np.array(p_sr, float); hb = np.full(len(psr), np.nan)
    if np.isfinite(psr).any():
        hb[np.isfinite(psr)] = holm(psr[np.isfinite(psr)])
    for i, m in enumerate(others):
        out[m].update(p_ranksum=p_rs[i], p_ranksum_holm=float(ha[i]),
                      p_signedrank=None if not np.isfinite(p_sr[i]) else p_sr[i],
                      p_signedrank_holm=None if not np.isfinite(hb[i]) else float(hb[i]))
    return out


def ratio_stats(vals, base="W"):
    """Per-seed ratio method/base (seed-paired), median and IQR."""
    out = {}
    for m, v in vals.items():
        if m == base:
            continue
        r = np.asarray(v, float) / np.asarray(vals[base], float)
        out[m] = describe(r)
    return out


def save_summary(key, obj):
    """Locked read-modify-write with an atomic replace (several review scripts run concurrently)."""
    import fcntl
    with open(SUMMARY + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        S = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
        S[key] = obj
        tmp = SUMMARY + ".tmp"
        json.dump(S, open(tmp, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        os.replace(tmp, SUMMARY)
        fcntl.flock(lk, fcntl.LOCK_UN)


# ------------------------------------------------------------------ single tower
def single_tower():
    import analyze
    from bench import METHODS, SEEDS
    sys.path.insert(0, os.path.join(ROOT, "paper_ideaA", "scripts"))
    import paper_numbers as pn
    res = {}
    for inst in BENCH_V2:
        I = Instance(inst)
        R, src = analyze.reference(I, "bi")
        lo, hi = R.min(0), R.max(0)
        _, fd = pn.single(inst)              # paper definition of the best-known exact front
        FB = fd["FB"]
        # engineering HV reference as analyze.py
        As = [analyze.load(inst, "bi", m, s)[0] for m in METHODS for s in range(SEEDS)]
        As.append(np.load(os.path.join(OUT, f"{inst}_milp_bi.npz"))["A"])
        Aall = np.unique(np.vstack(As), axis=0)
        Pall = I.F(Aall, "bi", "exact")
        cache = {a.tobytes(): f for a, f in zip(Aall, Pall)}
        E = np.column_stack([Pall[:, 0], np.log10(Pall[:, 1])]); Eref = E[nd_mask(E)]
        elo, ehi = Eref.min(0), Eref.max(0)
        hv_e_ref = hypervolume(normalize(Eref, elo, ehi), np.ones(2) * 1.1)
        per = {m: {k: [] for k in ("HV", "IGDp", "eps", "gap0.5", "gap1", "gap2", "HVeng", "time")} for m in METHODS}
        for m in METHODS:
            for s in range(SEEDS):
                A, F, t, _ = analyze.load(inst, "bi", m, s)
                q = qspace(F, R, lo, hi)
                Fe = np.array([cache[a.tobytes()] for a in A])
                Fe = Fe[nd_mask(Fe)]
                Ee = np.column_stack([Fe[:, 0], np.log10(Fe[:, 1])])
                for k in ("HV", "IGDp", "eps"):
                    per[m][k].append(q[k])
                for lab, p in (("gap0.5", 0.005), ("gap1", 0.01), ("gap2", 0.02)):
                    per[m][lab].append(gap(Fe, FB, p))
                per[m]["HVeng"].append(hypervolume(normalize(Ee, elo, ehi), np.ones(2) * 1.1) / hv_e_ref)
                per[m]["time"].append(t)
        o = dict(reference_qubo=src, n_ref=int(len(R)), FB_cost_at={f"{p:g}": cost_at(FB, p) for p in (0.005, 0.01, 0.02)},
                 n_seeds=SEEDS, time_med={m: float(np.median(per[m]["time"])) for m in METHODS})
        for k, hb in (("HV", True), ("IGDp", False), ("eps", False), ("gap0.5", False), ("gap1", False),
                      ("gap2", False), ("HVeng", True)):
            o[k] = compare({m: per[m][k] for m in METHODS}, higher_better=hb, paired=("PBI",))
        o["HV_ratio_to_W_perseed"] = ratio_stats({m: per[m]["HV"] for m in METHODS})
        o["per_seed"] = {m: {k: [None if not np.isfinite(x) else float(x) for x in v] for k, v in per[m].items()}
                         for m in METHODS}
        res[inst] = o
        print(inst, {m: (round(o["HV"][m]["med"], 4), o["gap1"][m]["med"], round(o["HV"][m].get("p_ranksum_holm", 1), 4))
                     for m in METHODS}, flush=True)
    return res


# ------------------------------------------------------------------ farm
FARM_METHODS = ("W", "PBI", "NSGA", "NSGA10")
EN_T = (0.1, 0.3, 1.0)


def farm_EN(Fm, A, cache):
    """Exact E[N] of flat farm plans; per-tower P cached per (class, tower plan)."""
    import rbi
    A = np.atleast_2d(A)
    P = np.zeros(len(A))
    for k in {int(c) for c in Fm.members}:
        towers = np.flatnonzero(Fm.members == k)
        blocks = np.concatenate([A[:, t * Fm.nd:(t + 1) * Fm.nd] for t in towers])
        U, inv = np.unique(blocks, axis=0, return_inverse=True)
        c = cache.setdefault(k, {})
        need = [i for i, u in enumerate(U) if u.tobytes() not in c]
        if need:
            pv = rbi.psys_exact(Fm.I[k].tab, U[need])
            for i, p in zip(need, pv):
                c[U[i].tobytes()] = p
        pu = np.array([c[u.tobytes()] for u in U])
        P += pu[inv.ravel()].reshape(len(towers), len(A)).sum(0)
    return P


def farm_exact(Fm, A, cache):
    F = Fm.F_fast(A)
    F[:, 1] = farm_EN(Fm, A, cache)
    return F


def farm_reference(farm, Fm, runs):
    """Rq (QUBO-space union front) and Fopt (exact front incl. baselines), as farm_opt.analyze;
    cached so that tasks 2 and 3 use the same reference."""
    import pickle
    from farm_opt import baselines
    fn = os.path.join(RS, f"farm_ref_{farm}.npz")
    cfn = os.path.join(RS, f"farm_Pcache_{farm}.pkl")
    cache = pickle.load(open(cfn, "rb")) if os.path.exists(cfn) else {}
    if os.path.exists(fn):
        d = np.load(fn)
        return d["Rq"], d["Fopt"], d["Aopt"], cache
    Aref = np.load(os.path.join(OUT, "farm", f"{farm}_ref.npz"))["A"]
    allA = np.unique(np.vstack([Aref] + [r[0] for m in FARM_METHODS for r in runs[m]]), axis=0)
    G = Fm.F_fast(allA)
    Rq = G[nd_mask(G)]
    B = baselines(Fm)
    Aall = np.unique(np.vstack([allA] + [b for b in B.values() if len(b)]), axis=0)
    Ex = farm_exact(Fm, Aall, cache)
    m = nd_mask(Ex); o = np.argsort(Ex[m, 0])
    Aopt, Fopt = Aall[m][o], Ex[m][o]
    np.savez(fn, Rq=Rq, Fopt=Fopt, Aopt=Aopt.astype(np.int8))
    pickle.dump(cache, open(cfn, "wb"))
    return Rq, Fopt, Aopt, cache


def farm_indicators(Fm, A, F, Rq, Fopt, cache):
    lo, hi = Rq.min(0), Rq.max(0)
    q = qspace(F, Rq, lo, hi)
    gg = np.array([100 * (cost_at(F, r[1]) - r[0]) / max(r[0], 1e-9) for r in Rq if r[0] > 1])
    fin = np.isfinite(gg)
    q["gapq_med"] = float(np.median(gg[fin])) if fin.any() else np.nan
    q["coverage"] = float(fin.mean())
    for t in EN_T:
        q[f"gapq@{t:g}"] = gap(nd_front(F), Rq, t)
    Fe = farm_exact(Fm, A, cache)
    Fe = Fe[nd_mask(Fe)]
    lv = np.geomspace(max(Fopt[:, 1].min() * 1.05, 0.02), 1.0, 30)
    g = [gap(Fe, Fopt, p) for p in lv]
    g = [x for x in g if np.isfinite(x)]
    q["gapx_mean"] = float(np.mean(g)) if g else np.nan
    for t in EN_T:
        q[f"gapx@{t:g}"] = gap(Fe, Fopt, t)
    return q


FARM_KEYS = (("HV", True), ("IGDp", False), ("eps", False), ("gapq_med", False), ("coverage", True),
             ("gapq@0.1", False), ("gapq@0.3", False), ("gapq@1", False),
             ("gapx_mean", False), ("gapx@0.1", False), ("gapx@0.3", False), ("gapx@1", False))


def farm_stats(farm):
    import pickle
    from farm_opt import Farm
    Fm = Farm(farm)
    runs = {m: [] for m in FARM_METHODS}
    for m in FARM_METHODS:
        for s in range(20):
            z = np.load(os.path.join(OUT, "farm", f"{farm}_{m}_s{s}.npz"))
            runs[m].append((z["A"], z["F"], float(z["time"]), int(z["evals"])))
    Rq, Fopt, _, cache = farm_reference(farm, Fm, runs)
    per = {m: {k: [] for k, _ in FARM_KEYS} for m in FARM_METHODS}
    for m in FARM_METHODS:
        for r in runs[m]:
            q = farm_indicators(Fm, r[0], r[1], Rq, Fopt, cache)
            for k, _ in FARM_KEYS:
                per[m][k].append(q[k])
        print(farm, m, "done", flush=True)
    pickle.dump(cache, open(os.path.join(RS, f"farm_Pcache_{farm}.pkl"), "wb"))
    o = dict(n_ref_qubo=int(len(Rq)), n_opt_exact=int(len(Fopt)),
             opt_cost_at={f"{t:g}": cost_at(Fopt, t) for t in EN_T},
             time_med={m: float(np.median([r[2] for r in runs[m]])) for m in FARM_METHODS},
             evals_med={m: float(np.median([r[3] for r in runs[m]])) for m in FARM_METHODS})
    for k, hb in FARM_KEYS:
        o[k] = compare({m: per[m][k] for m in FARM_METHODS}, higher_better=hb, paired=("PBI",))
    o["HV_ratio_to_W_perseed"] = ratio_stats({m: per[m]["HV"] for m in FARM_METHODS})
    o["per_seed"] = {m: {k: [None if not np.isfinite(x) else float(x) for x in v] for k, v in per[m].items()}
                     for m in FARM_METHODS}
    return o


if __name__ == "__main__":
    what = sys.argv[1:] or ["single", "F12", "F30"]
    if "single" in what:
        save_summary("task1_single_tower", single_tower())
    for farm in ("F12", "F30"):
        if farm in what:
            save_summary(f"task1_farm_{farm}", farm_stats(farm))
    print("written", SUMMARY)
