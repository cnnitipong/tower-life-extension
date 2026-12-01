"""Multi-objective factorization-machine quantum(-inspired) annealing (MO-FMQA)
with weighted-sum (W) and penalty-boundary-intersection (PBI) QUBO acquisition.

Paper version of ``mooce.fm.mo_fmqa`` with
  * PBI acquisition modes
      'lin'   : sequential linearised PBI-QUBO, fixed Hamming trust region
                (the original testbed variant),
      'tr'    : sequential linearised PBI-QUBO with an adaptive trust region
                (accept a step only if the surrogate PBI value improves),
      'exact' : annealing of the exact (quartic) PBI value of the surrogates
                (higher-order, non-QUBO ablation; ``mooce.anneal_pbi``);
  * 'HYB' method: the batch alternates W-QUBO and PBI-QUBO acquisitions;
  * a record of what the surrogate predicted for every acquired point, so the
    prediction error at the acquisition points can be analysed afterwards.
"""
from __future__ import annotations

import time

import numpy as np

from .anneal import VarStructure, anneal
from .anneal_pbi import anneal_pbi
from .fm import fm_r2, train_fm
from .ga_acq import ga_minimize
from .pareto import nd_mask
from .qubo import QuadModel
from .scalarize import eval_models, normalize_models, pbi_model, pbi_values, wsum_model


def _pbi_lin(nm, w, theta, struct, x0, rho, seq_iters, n_reads, n_sweeps, rng):
    pool = []
    for _ in range(seq_iters):
        H = pbi_model(nm, w, theta, x0=x0, rho=rho)
        Xs, _ = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps, seed=int(rng.integers(1 << 30)))
        pool.append(Xs)
        g = pbi_values(eval_models(nm, Xs), w, theta)
        x0 = Xs[np.argmin(g)].astype(float)
    return np.vstack(pool), len(pool)


def _pbi_tr(nm, w, theta, struct, x0, rho, max_iter, n_reads, n_sweeps, rng):
    x0 = np.asarray(x0, np.int8)
    g0 = float(pbi_values(eval_models(nm, x0[None, :]), w, theta)[0])
    rho_cur = rho
    pool = []
    n_q = 0
    for _ in range(max_iter):
        H = pbi_model(nm, w, theta, x0=x0.astype(float), rho=rho_cur)
        Xa, _ = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps, seed=int(rng.integers(1 << 30)))
        nw = max(4, n_reads // 2)
        Xb, _ = anneal(H, struct, n_reads=nw, n_sweeps=max(100, n_sweeps // 2),
                       seed=int(rng.integers(1 << 30)), init=np.repeat(x0[None, :], nw, 0))
        Xn = np.vstack([Xa, Xb])
        n_q += 1
        pool.append(Xn)
        g = pbi_values(eval_models(nm, Xn), w, theta)
        j = int(np.argmin(g))
        if g[j] < g0 - 1e-9 * (1 + abs(g0)):
            g0, x0 = float(g[j]), Xn[j].copy()
            rho_cur = max(rho, rho_cur / 2)
        else:
            rho_cur *= 4.0
            if rho_cur > rho * 4 ** 4:
                break
    return np.vstack(pool), n_q


def mo_fmqa(evaluate, struct: VarStructure, M, exact_models: dict, X0, F0, budget, weights,
            method="W", batch=10, theta=20.0, n_reads=48, n_sweeps=600, fm_k=8, fm_epochs=800,
            seq_iters=3, rho=0.02, pbi_mode="lin", tr_iters=6, seed=0, log=None,
            ga_pop=100, ga_gens=200):
    """Returns dict(X, F, pred, tag, widx, hist).

    evaluate(Xn) -> true objective rows; exact_models: {k: QuadModel} for
    analytically known objectives; the others get a factorization machine.
    pred[i] holds the surrogate prediction (physical units) of the point i
    at the moment it was acquired (NaN for the initial design).
    tag[i]: 0 initial, 1 W acquisition, 2 PBI acquisition, 3 random fallback.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X0, np.int8).copy()
    F = np.asarray(F0, float).copy()
    pred = np.full_like(F, np.nan)
    tag = np.zeros(len(X), np.int8)
    widx = -np.ones(len(X), np.int64)
    hist = []
    wcycle = rng.permutation(len(weights))
    cursor = 0
    it = 0
    seen = {x.tobytes() for x in X}
    while len(X) < budget:
        t0 = time.time()
        models, r2 = [], []
        for k in range(M):
            if k in exact_models:
                models.append(exact_models[k])
                r2.append(1.0)
            else:
                mdl = train_fm(X, F[:, k], k=fm_k, epochs=fm_epochs, seed=seed + it)
                models.append(mdl)
                r2.append(fm_r2(mdl, X, F[:, k]))
        t_fit = time.time() - t0
        ok = nd_mask(F)
        z_star = F.min(0)
        z_nad = F[ok].max(0)
        z_nad = np.where(z_nad - z_star < 1e-9, z_star + 1.0, z_nad)
        nm = normalize_models(models, z_star, z_nad)
        Fn_data = (F - z_star) / (z_nad - z_star)
        new, ntag, nw = [], [], []
        tries = 0
        n_qubo = 0
        need = min(batch, budget - len(X))
        while len(new) < need and tries < 4 * batch:
            wi = int(wcycle[cursor % len(weights)])
            w = weights[wi]
            cursor += 1
            tries += 1
            m = method
            if method == "HYB":
                m = "W" if len(new) % 2 == 0 else "PBI"
            if m == "WGA":                       # ablation: GA instead of annealing
                H = wsum_model(nm, w)
                Xs, _ = ga_minimize(H.energy, struct, rng, pop=ga_pop, gens=ga_gens)
                n_qubo += 1
                score = eval_models(nm, Xs) @ w
                tg = 1
            elif m == "W":
                H = wsum_model(nm, w)
                Xs, _ = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps, seed=int(rng.integers(1 << 30)))
                n_qubo += 1
                score = eval_models(nm, Xs) @ w
                tg = 1
            else:
                g_data = pbi_values(Fn_data, w, theta)
                x0 = X[int(np.argmin(g_data))]
                if pbi_mode == "lin":
                    Xs, nq = _pbi_lin(nm, w, theta, struct, x0.astype(float), rho, seq_iters,
                                      n_reads, n_sweeps, rng)
                elif pbi_mode == "tr":
                    Xs, nq = _pbi_tr(nm, w, theta, struct, x0, rho, tr_iters, n_reads, n_sweeps, rng)
                elif pbi_mode == "exact":
                    Xs, _ = anneal_pbi(nm, w, theta, struct, n_reads=n_reads, n_sweeps=n_sweeps,
                                       seed=int(rng.integers(1 << 30)))
                    nq = 1
                else:
                    raise ValueError(pbi_mode)
                n_qubo += nq
                score = pbi_values(eval_models(nm, Xs), w, theta)
                tg = 2
            for j in np.argsort(score):
                key = Xs[j].tobytes()
                if key in seen:
                    continue
                seen.add(key)
                new.append(Xs[j].copy())
                ntag.append(tg)
                nw.append(wi)
                break
        while len(new) < need:          # exploration fallback (rarely used)
            x = struct.random_states(1, rng)[0]
            if x.tobytes() in seen:
                continue
            seen.add(x.tobytes())
            new.append(x)
            ntag.append(3)
            nw.append(-1)
        Xn = np.array(new, np.int8)
        P = np.column_stack([m.energy(Xn) for m in models])
        t1 = time.time()
        Fn_true = np.atleast_2d(evaluate(Xn))
        t_eval = time.time() - t1
        X = np.vstack([X, Xn])
        F = np.vstack([F, Fn_true])
        pred = np.vstack([pred, P])
        tag = np.concatenate([tag, np.array(ntag, np.int8)])
        widx = np.concatenate([widx, np.array(nw, np.int64)])
        it += 1
        rec = dict(it=it, n_eval=len(X), r2=r2, t=time.time() - t0, t_fit=t_fit, t_eval=t_eval,
                   n_qubo=n_qubo)
        hist.append(rec)
        if log:
            log(rec)
    return dict(X=X, F=F, pred=pred, tag=tag, widx=widx, hist=hist)
