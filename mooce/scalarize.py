"""Scalarised multi-objective QUBO builders: W-QUBO and PBI-QUBO.

All objectives are minimised.  Every objective is a QuadModel (exact physics
term or surrogate).  Normalisation uses an ideal point z* and nadir z^nad:

    f~_k(x) = (f_k(x) - z*_k) / (z^nad_k - z*_k)

W-QUBO   :  H_w(x)   = sum_k w_k f~_k(x)                         (+ penalties)
PBI-QUBO :  H_pbi(x) = d1(x) + theta * d2(x)^2                    (+ penalties)
            d1 = lam^.f~(x),  d2^2 = f~^T (I - lam^ lam^^T) f~,  lam^ = lam/|lam|

d2^2 is quadratic in x when every f~_k is linear in x (exact PBI-QUBO).  When
some f~_k is quadratic, d2^2 is quartic; we then use the *sequential*
PBI-QUBO: d1 is kept exact, the f~_k inside d2^2 are replaced by their
single-flip-exact linearisation about the incumbent x0, and a Hamming trust
region rho*|x-x0|_1 is added.  The incumbent is updated with the exact
(quartic) PBI value until it stops improving.
"""
from __future__ import annotations

import itertools

import numpy as np

from .anneal import VarStructure, anneal, unique_rows
from .qubo import QuadModel


# ------------------------------------------------------------------ weights
def das_dennis(M, H):
    """Simplex-lattice weights (Das & Dennis 1998)."""
    pts = []
    for c in itertools.combinations(range(H + M - 1), M - 1):
        prev = -1
        w = []
        for ci in c:
            w.append(ci - prev - 1)
            prev = ci
        w.append(H + M - 1 - prev - 1)
        pts.append(w)
    return np.asarray(pts, float) / H


def weights_for(M, n_target):
    H = 1
    while len(das_dennis(M, H + 1)) <= n_target:
        H += 1
    return das_dennis(M, H)


# ------------------------------------------------------------ normalisation
def normalize_models(models, z_star, z_nad):
    out = []
    for m, a, b in zip(models, z_star, z_nad):
        s = 1.0 / max(b - a, 1e-12)
        out.append((m + (-a)) * s)
    return out


def wsum_model(nmodels, w):
    H = QuadModel(nmodels[0].n)
    for wk, m in zip(w, nmodels):
        if wk != 0:
            H.iadd(m, wk)
    return H


def pbi_model(nmodels, lam, theta, x0=None, rho=0.0, eps_dir=1e-3):
    """PBI-QUBO (exact if all models linear, else linearised d2^2 about x0)."""
    lam = np.asarray(lam, float) + eps_dir          # avoid exactly-axis rays
    lh = lam / np.linalg.norm(lam)
    n = nmodels[0].n
    M = len(nmodels)
    d1 = QuadModel(n)
    for lk, m in zip(lh, nmodels):
        d1.iadd(m, lk)
    lin = []
    for m in nmodels:
        if m.is_linear:
            lin.append((m.h.copy(), m.c))
        else:
            if x0 is None:
                raise ValueError("quadratic objective needs x0 for PBI linearisation")
            lin.append(m.linearize(x0))
    P = np.eye(M) - np.outer(lh, lh)
    d2 = QuadModel(n)
    for k in range(M):
        for l in range(M):
            if abs(P[k, l]) > 1e-15:
                d2.add_product(lin[k][0], lin[k][1], lin[l][0], lin[l][1], P[k, l])
    H = d1.iadd(d2, theta)
    if rho > 0 and x0 is not None:
        x0 = np.asarray(x0, float)
        H.add_linear(rho * (1 - 2 * x0), rho * x0.sum())
    return H


def pbi_values(Fn, lam, theta, squared=True, eps_dir=1e-3):
    """PBI of normalised objective rows Fn (k x M)."""
    lam = np.asarray(lam, float) + eps_dir
    lh = lam / np.linalg.norm(lam)
    d1 = Fn @ lh
    d2 = np.linalg.norm(Fn - np.outer(d1, lh), axis=1)
    return d1 + theta * (d2 ** 2 if squared else d2)


def eval_models(models, X):
    return np.column_stack([m.energy(X) for m in models])


# ---------------------------------------------------------------- ideal/nadir
def payoff_table(models, penalty, struct, n_reads=64, n_sweeps=800, seed=0, tie=1e-3,
                 feasible=None):
    """Ideal and nadir estimates from single-objective QUBO solves."""
    M = len(models)
    # crude scale for tie-breaking
    spans = []
    rng = np.random.default_rng(seed)
    Xr = struct.random_states(200, rng)
    Fr = eval_models(models, Xr)
    spans = Fr.max(0) - Fr.min(0) + 1e-12
    rows = []
    for k in range(M):
        H = QuadModel(models[0].n)
        for j in range(M):
            H.iadd(models[j], (1.0 if j == k else tie) / spans[j])
        H.iadd(penalty, 1.0)
        X, E = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps, seed=seed + k)
        if feasible is not None:
            ok = feasible(X)
            if ok.any():
                X = X[ok]
        rows.append(eval_models(models, X[:1])[0])
    T = np.array(rows)
    return T.diagonal().copy(), T.max(0), T


# ------------------------------------------------------------- sweep driver
def scalarized_sweep(models, penalty, struct, weights, method="W", z_star=None, z_nad=None,
                     theta=5.0, n_reads=64, n_sweeps=1000, seed=0, seq_iters=6, rho=0.0,
                     keep_per_weight=8, feasible=None, penalty_scale_pbi=True, verbose=False):
    """Run W-QUBO or PBI-QUBO for every weight vector.

    Returns dict with X (archive of distinct feasible samples kept per weight),
    widx (weight id per row), Fs (surrogate objective values) and stats.
    """
    nm = normalize_models(models, z_star, z_nad)
    all_lin = all(m.is_linear for m in nm)
    Xs, W, stats = [], [], []
    for wi, w in enumerate(weights):
        if method == "W":
            H = wsum_model(nm, w).iadd(penalty, 1.0)
            X, E = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps, seed=seed + 31 * wi)
            n_qubo = 1
        elif method == "PBI":
            pen_scale = (1.0 + theta) if penalty_scale_pbi else 1.0
            if all_lin:
                H = pbi_model(nm, w, theta).iadd(penalty, pen_scale)
                X, E = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps, seed=seed + 31 * wi)
                n_qubo = 1
            else:
                # warm start from the weighted-sum optimum of the same direction
                H0 = wsum_model(nm, w).iadd(penalty, 1.0)
                X, E = anneal(H0, struct, n_reads=n_reads, n_sweeps=n_sweeps, seed=seed + 31 * wi)
                ok = feasible(X) if feasible is not None else np.ones(len(X), bool)
                Xf = X[ok] if ok.any() else X
                Fn = eval_models(nm, Xf)
                g = pbi_values(Fn, w, theta)
                x0 = Xf[np.argmin(g)].copy()
                g0 = g.min()
                pool = [X]
                n_qubo = 1
                for it in range(seq_iters):
                    H = pbi_model(nm, w, theta, x0=x0, rho=rho).iadd(penalty, pen_scale)
                    init = np.vstack([x0[None, :]] * (n_reads // 4) + [Xf[: max(1, n_reads // 4)]])
                    Xa, Ea = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps,
                                    seed=seed + 31 * wi + 1000 * (it + 1))
                    Xb, Eb = anneal(H, struct, n_reads=len(init), n_sweeps=max(100, n_sweeps // 2),
                                    seed=seed + 31 * wi + 2000 * (it + 1), init=init)
                    Xn = np.vstack([Xa, Xb])
                    n_qubo += 1
                    pool.append(Xn)
                    ok = feasible(Xn) if feasible is not None else np.ones(len(Xn), bool)
                    if not ok.any():
                        continue
                    Xf = Xn[ok]
                    g = pbi_values(eval_models(nm, Xf), w, theta)
                    if g.min() < g0 - 1e-9:
                        g0 = g.min()
                        x0 = Xf[np.argmin(g)].copy()
                    else:
                        break
                X = np.vstack(pool)
        else:
            raise ValueError(method)
        ok = feasible(X) if feasible is not None else np.ones(len(X), bool)
        X = X[ok]
        if len(X) == 0:
            stats.append(dict(w=w, n_feasible=0, n_qubo=n_qubo))
            continue
        X = unique_rows(X)
        Fn = eval_models(nm, X)
        score = Fn @ w if method == "W" else pbi_values(Fn, w, theta)
        o = np.argsort(score)[:keep_per_weight]
        Xs.append(X[o])
        W.extend([wi] * len(o))
        stats.append(dict(w=w, n_feasible=int(ok.sum()), n_qubo=n_qubo, best=float(score[o[0]])))
        if verbose:
            print(method, wi, w, "best", score[o[0]], "nq", n_qubo)
    Xall = np.vstack(Xs) if Xs else np.zeros((0, models[0].n), np.int8)
    return dict(X=Xall, widx=np.array(W), Fs=eval_models(models, Xall) if len(Xall) else None,
                stats=stats)


def penalty_weight(models_norm, struct, weights_scale=1.0, n_probe=32, factor=3.0, seed=0):
    """Penalty coefficient = factor x largest single-move objective change."""
    rng = np.random.default_rng(seed)
    X = struct.random_states(n_probe, rng)
    mx = 0.0
    for m in models_norm:
        for x in X:
            f = m.field(x)
            mx = max(mx, np.abs(f).max())
    return factor * mx * weights_scale


# ------------------------------------------------- re-expandable objectives
class ExactQuad:
    """Objective that is exactly a QUBO (expansion point irrelevant)."""

    exact_quadratic = True

    def __init__(self, model: QuadModel):
        self.model = model

    def value(self, X):
        return self.model.energy(X)

    def local(self, x0):
        return self.model


def sequential_sweep(objs, penalty, struct, weights, method="W", z_star=None, z_nad=None,
                     theta=20.0, n_reads=48, n_sweeps=600, max_iter=6, rho=0.0, seed=0,
                     keep_per_weight=6, feasible=None, x_start=None, continuation=True,
                     pen_scale_pbi=None, verbose=False, start_fn=None, n_warm=None):
    """W-/PBI-QUBO sweep for objectives given as local quadratic models.

    start_fn(w) -> x0 optionally provides a per-weight starting point.

    objs[k].value(X) gives exact objective values (e.g. from FEA-derived
    information matrices); objs[k].local(x0) a QUBO model valid near x0.
    Each weight vector is solved by a sequence of QUBOs re-expanded about the
    incumbent, accepting only exact improvements of the scalarised value.
    """
    z_star = np.asarray(z_star, float)
    span = np.maximum(np.asarray(z_nad, float) - z_star, 1e-12)
    n = struct.n
    if pen_scale_pbi is None:
        pen_scale_pbi = 1.0 + theta
    all_exact = all(getattr(o, "exact_quadratic", False) for o in objs)

    def exact_norm(X):
        return (np.column_stack([o.value(X) for o in objs]) - z_star) / span

    Xs, W, stats = [], [], []
    x_prev = None if x_start is None else np.asarray(x_start, np.int8)
    rng = np.random.default_rng(seed)
    for wi, w in enumerate(weights):
        w = np.asarray(w, float)
        x0 = x_prev if (continuation and x_prev is not None) else (
            None if x_start is None else np.asarray(x_start, np.int8))
        if start_fn is not None:
            x0 = np.asarray(start_fn(w), np.int8)
        best_g, best_x = np.inf, None
        pool_X, pool_g = [], []
        n_q = 0
        rho_cur = rho
        for it in range(max_iter):
            xe = np.zeros(n, np.int8) if x0 is None else x0
            models = [o.local(xe) for o in objs]
            nm = normalize_models(models, z_star, z_star + span)
            if method == "W":
                H = wsum_model(nm, w).iadd(penalty, 1.0)
                if rho_cur > 0 and x0 is not None:
                    xf = xe.astype(float)
                    H.add_linear(rho_cur * (1 - 2 * xf), rho_cur * xf.sum())
            else:
                H = pbi_model(nm, w, theta, x0=xe, rho=rho_cur).iadd(penalty, pen_scale_pbi)
            Xa, _ = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps,
                           seed=int(rng.integers(1 << 30)))
            if x0 is not None:
                nw = n_warm if n_warm is not None else max(4, n_reads // 2)
                Xb, _ = anneal(H, struct, n_reads=nw,
                               n_sweeps=max(100, n_sweeps // 2),
                               seed=int(rng.integers(1 << 30)),
                               init=np.repeat(x0[None, :], nw, 0))
                Xn = np.vstack([Xa, Xb])
            else:
                Xn = Xa
            n_q += 1
            if x0 is not None and it == 0:
                Xn = np.vstack([Xn, x0[None, :]])
            if feasible is not None:
                ok = feasible(Xn)
                Xn = Xn[ok]
                if len(Xn) == 0:
                    continue
            Fn = exact_norm(Xn)
            g = Fn @ w if method == "W" else pbi_values(Fn, w, theta)
            pool_X.append(Xn)
            pool_g.append(g)
            j = int(np.argmin(g))
            if g[j] < best_g - 1e-10 * (1 + abs(best_g)):
                best_g, best_x = g[j], Xn[j].copy()
                x0 = best_x
                rho_cur = max(rho, rho_cur / 2)          # trust region: expand
            else:
                if all_exact or rho <= 0:
                    break
                rho_cur *= 4.0                            # shrink and retry
                if rho_cur > rho * 4 ** 4:
                    break
            if method == "W" and all_exact:
                break
        if not pool_X:
            stats.append(dict(w=w.tolist(), n_qubo=n_q, best=None))
            continue
        Xp = np.vstack(pool_X)
        gp = np.concatenate(pool_g)
        _, idx = np.unique(Xp, axis=0, return_index=True)
        Xp, gp = Xp[idx], gp[idx]
        o = np.argsort(gp)[:keep_per_weight]
        Xs.append(Xp[o])
        W.extend([wi] * len(o))
        stats.append(dict(w=w.tolist(), n_qubo=n_q, best=float(best_g)))
        x_prev = best_x
        if verbose:
            print(f"{method} w{wi} {np.round(w, 3)} best={best_g:.4f} iters={n_q}", flush=True)
    Xall = np.vstack(Xs) if Xs else np.zeros((0, n), np.int8)
    F = np.column_stack([o.value(Xall) for o in objs]) if len(Xall) else np.zeros((0, len(objs)))
    return dict(X=Xall, widx=np.array(W), F=F, stats=stats)
