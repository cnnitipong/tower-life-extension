"""Task 5 of the solver review: farm questions answered with the decomposition machinery.

Per class k the candidate tower plans are every plan of the four gap-filled class MILP fronts
(results/ideaA/A24u__farmcls-<code>_milp_bi{,_noreinsp,_nofes,_nofes_noreinsp}.npz) plus 'do
nothing', each with its tower cost (I.F, incl. section access and lost production), its exact
tower P (rbi.psys_exact under the farm posterior) and the farm crews it needs (now / rope access /
mid-term).  E[N] = sum_t P_t is additive, so for a fixed set T of mobilised crews the farm optimum
is a multiple-choice knapsack over integer counts per class point (scipy milp, HiGHS):
    C_farm(e) = min_T [ min sum cost  s.t. sum P <= e, needs(point) subset of T ] + mob(T)
with T over the six closed crew sets {}, {R}, {now}, {now,E}, {now,R}, {now,E,R} (exact up to the
completeness of the class fronts; plans are not restricted to the R2-optimal points).

(a) per-tower limit: cheapest farm plan with EVERY tower P_t <= L (L = 0.5, 1, 2, 5 %), shared
    mobilisation, vs. the farm optimum at the same E[N].
(b) saving decomposition at E[N] = 0.1, 0.3, 1.0 and at the E[N] of the 1 % per-tower plan:
      C1 uniform per-tower target, every tower pays its own crews (towers planned independently)
      C2 uniform per-tower target, crews shared (farm pays each crew once)
      C3 differentiated (knapsack), every tower pays its own crews
      C4 differentiated, crews shared (farm optimum)
    mobilisation part = mean of (C1-C2) and (C3-C4); differentiation part = mean of (C2-C4) and
    (C1-C3) (two-path Shapley split; sums to C1-C4).  Mobilisation charges scaled by 0, 0.5, 1, 2, 3.
(c) placement of the low-toughness towers: other random layouts (seeds 0-19 of farm.classes) are
    evaluated without new probability tables: the raw class tables (F*_cls*_raw.pkl) give the
    survival likelihood, the farm posterior w(U) is recomputed for the new class counts, and the
    exact tower P of every candidate plan is recomputed with it.  Caveat: candidate plans are the
    seed-3 class fronts (optimised for the seed-3 posterior); layouts needing a (wake bin, low
    toughness) class without raw tables are skipped.

  python review_farm_decomp.py [F12] [F30]  -> summary.json ["task5_<farm>"]
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import rbi  # noqa: E402
from farm import FARMS, FOUT, MOB, SUBSETS, N_BINS, multipliers, layout  # noqa: E402
from problem import OUT, Instance, fname  # noqa: E402
from review_stats import save_summary  # noqa: E402

MOBV = np.array([MOB["now"], MOB["E"], MOB["R"]])
TAGS = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]     # (now, E, R)
EN_T = (0.1, 0.3, 1.0)
LIMITS = (0.005, 0.01, 0.02, 0.05)
SCALES = (0.0, 0.5, 1.0, 2.0, 3.0)


def needs(A):
    b, r = A % 6, A // 6
    return np.column_stack([(b > 0).any(1), np.isin(b, (4, 5)).any(1), (r > 0).any(1)]).astype(int)


class Classes:
    def __init__(self, farm):
        L = json.load(open(os.path.join(FOUT, f"{farm}_layout.json")))
        self.farm, self.info, self.members = farm, L["classes"], np.array(L["members"])
        self.wU = np.array(L["wU_farm"])
        self.pts = {}
        for c in self.info:
            I = Instance(c["name"])
            As = [np.zeros((1, I.nd), int)]
            for tag in SUBSETS:
                fn = os.path.join(OUT, f"{fname(c['name'])}_milp_bi{tag}.npz")
                if os.path.exists(fn):
                    As.append(np.load(fn)["A"])
            A = np.unique(np.vstack(As), axis=0)
            self.pts[c["k"]] = dict(I=I, A=A, cost=I.F(A, "bi")[:, 0], P=rbi.psys_exact(I.tab, A), need=needs(A))
        self.n = {c["k"]: c["n"] for c in self.info}

    def with_posterior(self, wU):
        """Exact tower P of every candidate under another farm posterior w(U) (same p tables)."""
        out = {}
        for k, d in self.pts.items():
            tab = dict(d["I"].tab)
            tab["w"] = (wU[:, None] * tab["wG"][None, :]).ravel()
            out[k] = dict(d, P=rbi.psys_exact(tab, d["A"]))
        return out


def _nd(cost, P):
    o = np.lexsort((P, cost))
    cm = np.minimum.accumulate(P[o])
    keep = np.r_[True, P[o][1:] < cm[:-1]]
    return o[keep]


def mckp(pts, n, e, cost_key="cost", allow=None):
    """min sum cost s.t. sum P <= e over integer counts; returns (cost, EN, counts dict) or None."""
    var, c, p = [], [], []
    for k, d in pts.items():
        idx = np.arange(len(d["A"])) if allow is None else np.flatnonzero(allow(d))
        if not len(idx):
            return None
        cc = d[cost_key][idx]; pp = d["P"][idx]
        keep = idx[_nd(cc, pp)]
        for j in keep:
            var.append((k, j)); c.append(d[cost_key][j]); p.append(d["P"][j])
    c, p = np.array(c), np.array(p)
    ks = list(pts)
    Aeq = np.zeros((len(ks), len(var)))
    for v, (k, j) in enumerate(var):
        Aeq[ks.index(k), v] = 1
    beq = np.array([n[k] for k in ks], float)
    ub = np.array([n[k] for k, _ in var], float)
    res = milp(c + 1e-9 * p, constraints=[LinearConstraint(Aeq, beq, beq), LinearConstraint(p[None], -np.inf, e)],
               integrality=np.ones(len(var)), bounds=Bounds(0, ub), options=dict(time_limit=120, mip_rel_gap=1e-9))
    if res.x is None:
        return None
    x = np.round(res.x).astype(int)
    counts = [(var[v], x[v]) for v in range(len(var)) if x[v] > 0]
    return float(c @ x), float(p @ x), counts


def actual_mob(pts, counts, scale):
    need = np.zeros(3, int)
    for (k, j), m in counts:
        need |= pts[k]["need"][j]
    return float(need @ MOBV * scale)


def farm_opt(pts, n, e, scale):
    """C4: differentiated, crews shared."""
    best = None
    for T in TAGS:
        Tm = np.array(T)
        r = mckp(pts, n, e, allow=lambda d: (d["need"] <= Tm).all(1))
        if r is None:
            continue
        tot = r[0] + actual_mob(pts, r[2], scale)
        if best is None or tot < best[0]:
            best = (tot, r[1], r[2])
    return best


def own_cost(pts, scale):
    return {k: dict(d, own=d["cost"] + d["need"] @ MOBV * scale) for k, d in pts.items()}


def diff_own(pts, n, e, scale):
    """C3: differentiated, every tower pays its own crews."""
    q = own_cost(pts, scale)
    r = mckp(q, n, e, cost_key="own")
    return None if r is None else (r[0], r[1], r[2])


_CURVES = {}


def uniform_curve(pts, n, scale, shared):
    key = (id(pts), scale, shared)
    if key not in _CURVES:
        _CURVES[key] = (pts, _uniform_curve(pts, n, scale, shared))   # keep pts alive so id stays unique
    return _CURVES[key][1]


def _uniform_curve(pts, n, scale, shared):
    """C1 / C2 as (cost, EN) staircase over all per-tower targets r."""
    rs = np.unique(np.concatenate([d["P"] for d in pts.values()]))
    rows = []
    for r in rs:
        if shared:
            best = None
            for T in TAGS:
                Tm = np.array(T); tot, en, need = 0.0, 0.0, np.zeros(3, int); ok = True
                for k, d in pts.items():
                    a = (d["P"] <= r * (1 + 1e-12)) & (d["need"] <= Tm).all(1)
                    if not a.any():
                        ok = False; break
                    j = np.flatnonzero(a)[np.argmin(d["cost"][a])]
                    tot += n[k] * d["cost"][j]; en += n[k] * d["P"][j]; need |= d["need"][j]
                if ok:
                    tot += need @ MOBV * scale
                    if best is None or tot < best[0]:
                        best = (tot, en)
            if best:
                rows.append(best)
        else:
            tot, en, ok, tsh, need = 0.0, 0.0, True, 0.0, np.zeros(3, int)
            for k, d in pts.items():
                own = d["cost"] + d["need"] @ MOBV * scale
                a = d["P"] <= r * (1 + 1e-12)
                if not a.any():
                    ok = False; break
                j = np.flatnonzero(a)[np.argmin(own[a])]
                tot += n[k] * own[j]; en += n[k] * d["P"][j]
                tsh += n[k] * d["cost"][j]; need |= d["need"][j]
            if ok:
                # shared == "paper": the tower-by-tower CHOICES, costed with farm (shared) mobilisation,
                # which is how farm_opt.baselines evaluates 'tower-by-tower (own mobilisation)'
                rows.append((tsh + need @ MOBV * scale, en) if shared == "paper" else (tot, en))
    return np.array(rows)


def cost_at(F, e):
    ok = F[:, 1] <= e * (1 + 1e-9)
    return float(F[ok, 0].min()) if ok.any() else np.inf


def per_tower_limit(pts, n, L, scale):
    best = None
    for T in TAGS:
        Tm = np.array(T); tot, en, need, ok, pmax = 0.0, 0.0, np.zeros(3, int), True, 0.0
        for k, d in pts.items():
            a = (d["P"] <= L * (1 + 1e-12)) & (d["need"] <= Tm).all(1)
            if not a.any():
                ok = False; break
            j = np.flatnonzero(a)[np.argmin(d["cost"][a])]
            tot += n[k] * d["cost"][j]; en += n[k] * d["P"][j]; need |= d["need"][j]; pmax = max(pmax, d["P"][j])
        if ok:
            tot += need @ MOBV * scale
            if best is None or tot < best[0]:
                best = (tot, en, pmax)
    return best


def tower_P_profile(pts, counts, info):
    low = {c["k"]: c["low_toughness"] for c in info}
    mult = {c["k"]: c["mult"] for c in info}
    Ps = [(pts[k]["P"][j], low[k], mult[k]) for (k, j), m in counts for _ in range(m)]
    P = np.array([p for p, _, _ in Ps]); lo = np.array([l for _, l, _ in Ps])
    return dict(P_max=float(P.max()), P_min=float(P.min()), n_above_1pct=int((P > 0.01).sum()),
                n_above_2pct=int((P > 0.02).sum()), P_mean_low_toughness=float(P[lo].mean()) if lo.any() else None,
                P_mean_normal=float(P[~lo].mean()))


def decomposition(pts, n, e, scale):
    C1c = uniform_curve(pts, n, scale, shared=False)
    C2c = uniform_curve(pts, n, scale, shared=True)
    C1, C2 = cost_at(C1c, e), cost_at(C2c, e)
    C1p = cost_at(uniform_curve(pts, n, scale, shared="paper"), e)
    r3, r4 = diff_own(pts, n, e, scale), farm_opt(pts, n, e, scale)
    C3, C4 = (r3[0] if r3 else np.inf), (r4[0] if r4 else np.inf)
    tot = C1 - C4
    mob = 0.5 * ((C1 - C2) + (C3 - C4)); dif = 0.5 * ((C2 - C4) + (C1 - C3))
    return dict(C1_uniform_own=C1, C1paper_towerbytower_choices_shared_cost=C1p,
                saving_vs_C1paper_pct=100 * (C1p - C4) / C1p if np.isfinite(C1p) and C1p > 0 else None,
                C2_uniform_shared=C2, C3_diff_own=C3, C4_farm_opt=C4,
                saving_total=tot, saving_total_pct_of_C1=100 * tot / C1 if np.isfinite(C1) and C1 > 0 else None,
                part_mobilisation=mob, part_differentiation=dif,
                share_mobilisation_pct=100 * mob / tot if tot > 0 else None,
                share_differentiation_pct=100 * dif / tot if tot > 0 else None,
                path_uniform_first=dict(mob=C1 - C2, diff=C2 - C4), path_diff_first=dict(diff=C1 - C3, mob=C3 - C4))


def run_farm(farm, quick=False):
    Cl = Classes(farm)
    pts, n = Cl.pts, Cl.n
    out = dict(n_candidates={str(k): int(len(d["A"])) for k, d in pts.items()},
               mob_kEUR=dict(MOB), note="costs kEUR (total incl. lost production and mobilisation); E[N] exact")
    # cross-check with the paper's reference (farm_opt.analyze opt_cost_at)
    S = json.load(open(os.path.join(FOUT, f"{farm}_summary.json")))
    out["check_vs_paper_opt_cost_at"] = {f"{e:g}": dict(paper=S["opt_cost_at"][f"{e:g}"],
                                                        mckp_exact=farm_opt(pts, n, e, 1.0)[0]) for e in EN_T}
    # (a)
    A = {}
    for L in LIMITS:
        r = per_tower_limit(pts, n, L, 1.0)
        if r is None:
            A[f"{L:g}"] = None; continue
        f = farm_opt(pts, n, r[1], 1.0)
        A[f"{L:g}"] = dict(per_tower_limit_cost=r[0], EN=r[1], max_tower_P=r[2], farm_opt_cost_same_EN=f[0],
                           farm_opt_EN=f[1], premium_pct=100 * (r[0] - f[0]) / f[0],
                           farm_opt_profile=tower_P_profile(pts, f[2], Cl.info))
        print(farm, "limit", L, {k: v for k, v in A[f"{L:g}"].items() if k != "farm_opt_profile"}, flush=True)
    out["a_per_tower_limit"] = A
    # (b)
    B = {}
    e1 = A["0.01"]["EN"] if A.get("0.01") else None
    for s in SCALES:
        B[f"mob_x{s:g}"] = {}
        for e in list(EN_T) + ([e1] if e1 else []):
            lab = f"EN{e:g}" if e in EN_T else f"EN_of_1pct_limit({e:.3f})"
            B[f"mob_x{s:g}"][lab] = decomposition(pts, n, e, s)
        print(farm, "mob x", s, {k: (round(v["saving_total_pct_of_C1"] or 0, 1), round(v["share_mobilisation_pct"] or 0, 0))
                                 for k, v in B[f"mob_x{s:g}"].items()}, flush=True)
    out["b_saving_decomposition"] = B
    if not quick:
        out["c_low_toughness_placement"] = placement(farm, Cl)
    return out


def placement(farm, Cl):
    f = FARMS[farm]
    m = multipliers(layout(farm)); m = m / m.max()
    edges = np.linspace(m.min(), m.max(), N_BINS + 1)
    b = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, N_BINS - 1)
    key2k = {(c["bin"], bool(c["low_toughness"])): c["k"] for c in Cl.info}
    raw = {c["k"]: pickle.load(open(os.path.join(FOUT, f"{farm}_cls{c['k']}_raw.pkl"), "rb"))[0] for c in Cl.info}
    U = raw[0]["U"]
    rows = {}
    for sd in range(20):
        rng = np.random.default_rng(sd)
        low = np.zeros(len(m), bool); low[rng.choice(len(m), f["n_low"], replace=False)] = True
        keys = [(int(b[t]), bool(low[t])) for t in range(len(m))]
        if any(k not in key2k for k in keys):
            rows[str(sd)] = dict(skipped="needs a (wake bin, low toughness) class without raw tables",
                                 missing=sorted({str(k) for k in keys if k not in key2k}))
            continue
        cnt = {}
        for k in keys:
            cnt[key2k[k]] = cnt.get(key2k[k], 0) + 1
        logw = -0.5 * U ** 2
        for k, c in cnt.items():
            logw = logw + c * np.sum(np.log(np.maximum(raw[k]["surv"], 1e-300)), axis=0)
        wU = np.exp(logw - logw.max()); wU /= wU.sum()
        pts = Cl.with_posterior(wU)
        n = {k: cnt.get(k, 0) for k in pts}
        pts = {k: d for k, d in pts.items() if n[k] > 0}
        n = {k: v for k, v in n.items() if v > 0}
        r = dict(low_mult=sorted(np.round(m[low], 3).tolist()), wU_TV_vs_seed3=float(0.5 * np.abs(wU - Cl.wU).sum()))
        r["EN_none"] = float(sum(n[k] * pts[k]["P"][np.flatnonzero((pts[k]["A"] == 0).all(1))[0]] for k in pts))
        for e in (0.3, 1.0):
            d = decomposition(pts, n, e, 1.0)
            fo = farm_opt(pts, n, e, 1.0)
            r[f"EN{e:g}"] = dict(farm_opt=d["C4_farm_opt"], tower_by_tower=d["C1_uniform_own"],
                                 uniform_shared=d["C2_uniform_shared"], saving_vs_tower_by_tower_pct=d["saving_total_pct_of_C1"],
                                 share_mobilisation_pct=d["share_mobilisation_pct"], profile=tower_P_profile(pts, fo[2], Cl.info))
        lim = per_tower_limit(pts, n, 0.01, 1.0)
        if lim:
            fo = farm_opt(pts, n, lim[1], 1.0)
            r["limit1pct"] = dict(cost=lim[0], EN=lim[1], farm_opt_same_EN=fo[0], premium_pct=100 * (lim[0] - fo[0]) / fo[0])
        rows[str(sd)] = r
        print(farm, "layout seed", sd, r["wU_TV_vs_seed3"], r["EN0.3"]["farm_opt"], r["EN0.3"]["saving_vs_tower_by_tower_pct"], flush=True)
    ok = {k: v for k, v in rows.items() if "skipped" not in v}
    agg = {}
    if ok:
        for e in ("EN0.3", "EN1"):
            fo = np.array([v[e]["farm_opt"] for v in ok.values()])
            sv = np.array([v[e]["saving_vs_tower_by_tower_pct"] for v in ok.values()])
            agg[e] = dict(farm_opt_cost_min=float(fo.min()), farm_opt_cost_med=float(np.median(fo)),
                          farm_opt_cost_max=float(fo.max()), saving_pct_min=float(sv.min()),
                          saving_pct_med=float(np.median(sv)), saving_pct_max=float(sv.max()),
                          seed3=ok.get("3", {}).get(e))
        pr = np.array([v["limit1pct"]["premium_pct"] for v in ok.values() if "limit1pct" in v])
        if len(pr):
            agg["limit1pct_premium_pct"] = dict(min=float(pr.min()), med=float(np.median(pr)), max=float(pr.max()))
    return dict(n_layouts_evaluated=len(ok), n_skipped=len(rows) - len(ok), aggregate=agg, rows=rows,
                caveat="candidate plans are the seed-3 class MILP fronts (R2-optimal under the seed-3 posterior), "
                       "re-evaluated exactly under each layout's posterior; class fronts were not re-solved")


if __name__ == "__main__":
    for farm in (sys.argv[1:] or ["F12", "F30"]):
        save_summary(f"task5_{farm}", run_farm(farm))
