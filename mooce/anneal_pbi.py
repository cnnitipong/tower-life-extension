"""Simulated annealing on the *exact* penalty-boundary-intersection (PBI)
scalarisation of several quadratic models (a higher-order, non-QUBO target).

PBI-QUBO must linearise the squared perpendicular distance d2^2 when the
objectives are themselves quadratic (d2^2 is then quartic).  This sampler
anneals the exact value

    g(x) = d1(x) + theta * d2(x)^2,   d1 = lam_hat . f(x),
    d2^2 = || f(x) - d1(x) lam_hat ||^2,

where f(x) = (f_1(x), ..., f_M(x)) are normalised quadratic models, using the
same constraint-preserving moves as ``mooce.anneal`` (one-hot group moves and
permutation swap / move).  The change of every f_k under a move is obtained
in O(1) from cached local fields, so g is updated exactly for each move.
It is used only as an ablation that measures the price of the QUBO
linearisation; it is not a QUBO and would need higher-order hardware.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .anneal import VarStructure


@njit(cache=True)
def _pbi(f, lh, theta):
    d1 = 0.0
    for k in range(f.shape[0]):
        d1 += lh[k] * f[k]
    d2 = 0.0
    for k in range(f.shape[0]):
        r = f[k] - d1 * lh[k]
        d2 += r * r
    return d1 + theta * d2


@njit(cache=True)
def _flip_all(Js, x, fields, i):
    d = 1 - 2 * x[i]
    x[i] += d
    M = Js.shape[0]
    n = x.shape[0]
    for k in range(M):
        for j in range(n):
            fields[k, j] += d * Js[k, i, j]


@njit(cache=True)
def _delta_group(Js, fields, a, b, df):
    for k in range(Js.shape[0]):
        df[k] = -fields[k, a] + fields[k, b] - Js[k, a, b]


@njit(cache=True)
def _delta_swap(Js, fields, va, vb, vc, vd, df):
    for k in range(Js.shape[0]):
        J = Js[k]
        df[k] = (-fields[k, va] - fields[k, vb] + fields[k, vc] + fields[k, vd]
                 + J[va, vb] - J[va, vc] - J[va, vd] - J[vb, vc] - J[vb, vd] + J[vc, vd])


@njit(parallel=True, cache=True)
def _anneal_pbi_kernel(Js, hs, cs, lh, theta, betas, n_reads, seed, free_idx, grp_ptr,
                       grp_idx, perm_var, init, has_init, greedy_passes):
    M = hs.shape[0]
    n = hs.shape[1]
    n_free = free_idx.shape[0]
    n_grp = grp_ptr.shape[0] - 1
    n_items = perm_var.shape[0]
    n_slots = perm_var.shape[1]
    Xout = np.zeros((n_reads, n), np.int8)
    Gout = np.zeros(n_reads)
    total = n_free + n_grp + n_items
    for r in prange(n_reads):
        np.random.seed(seed + 7919 * r)
        x = np.zeros(n, np.int8)
        active = np.zeros(max(n_grp, 1), np.int64)
        pos = np.zeros(max(n_items, 1), np.int64)
        occ = -np.ones(max(n_slots, 1), np.int64)
        if has_init:
            for i in range(n):
                x[i] = init[r % init.shape[0], i]
        else:
            for k in range(n_free):
                x[free_idx[k]] = 1 if np.random.random() < 0.5 else 0
            for g in range(n_grp):
                s = grp_ptr[g + 1] - grp_ptr[g]
                x[grp_idx[grp_ptr[g] + int(np.random.random() * s)]] = 1
            if n_items > 0:
                order = np.random.permutation(n_slots)
                for it in range(n_items):
                    x[perm_var[it, order[it]]] = 1
        for g in range(n_grp):
            a = -1
            for k in range(grp_ptr[g], grp_ptr[g + 1]):
                v = grp_idx[k]
                if x[v] == 1:
                    if a == -1:
                        a = v
                    else:
                        x[v] = 0
            if a == -1:
                a = grp_idx[grp_ptr[g]]
                x[a] = 1
            active[g] = a
        for it in range(n_items):
            p = -1
            for t in range(n_slots):
                v = perm_var[it, t]
                if x[v] == 1:
                    if p == -1 and occ[t] == -1:
                        p = t
                    else:
                        x[v] = 0
            if p == -1:
                for t in range(n_slots):
                    if occ[t] == -1:
                        p = t
                        break
                x[perm_var[it, p]] = 1
            pos[it] = p
            occ[p] = it
        # fields and objective values
        fields = np.zeros((M, n))
        f = np.zeros(M)
        for k in range(M):
            for j in range(n):
                fields[k, j] = hs[k, j]
            for i in range(n):
                if x[i]:
                    for j in range(n):
                        fields[k, j] += Js[k, i, j]
            e = cs[k]
            for i in range(n):
                if x[i]:
                    e += hs[k, i]
                    for j in range(i + 1, n):
                        if x[j]:
                            e += Js[k, i, j]
            f[k] = e
        gcur = _pbi(f, lh, theta)
        df = np.zeros(M)
        fn = np.zeros(M)
        for b in range(betas.shape[0]):
            beta = betas[b]
            for _m in range(total):
                u = np.random.random() * total
                if u < n_free:
                    i = free_idx[int(np.random.random() * n_free)]
                    for k in range(M):
                        df[k] = (1 - 2 * x[i]) * fields[k, i]
                        fn[k] = f[k] + df[k]
                    gn = _pbi(fn, lh, theta)
                    dE = gn - gcur
                    if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                        _flip_all(Js, x, fields, i)
                        for k in range(M):
                            f[k] = fn[k]
                        gcur = gn
                elif u < n_free + n_grp:
                    g = int(np.random.random() * n_grp)
                    s = grp_ptr[g + 1] - grp_ptr[g]
                    if s < 2:
                        continue
                    a = active[g]
                    k2 = int(np.random.random() * (s - 1))
                    bvar = grp_idx[grp_ptr[g] + k2]
                    if bvar == a:
                        bvar = grp_idx[grp_ptr[g] + s - 1]
                    _delta_group(Js, fields, a, bvar, df)
                    for k in range(M):
                        fn[k] = f[k] + df[k]
                    gn = _pbi(fn, lh, theta)
                    dE = gn - gcur
                    if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                        _flip_all(Js, x, fields, a)
                        _flip_all(Js, x, fields, bvar)
                        active[g] = bvar
                        for k in range(M):
                            f[k] = fn[k]
                        gcur = gn
                else:
                    it = int(np.random.random() * n_items)
                    p_i = pos[it]
                    t_new = int(np.random.random() * (n_slots - 1))
                    if t_new >= p_i:
                        t_new += 1
                    jt = occ[t_new]
                    if jt == -1:
                        va = perm_var[it, p_i]
                        vb = perm_var[it, t_new]
                        _delta_group(Js, fields, va, vb, df)
                        for k in range(M):
                            fn[k] = f[k] + df[k]
                        gn = _pbi(fn, lh, theta)
                        dE = gn - gcur
                        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                            _flip_all(Js, x, fields, va)
                            _flip_all(Js, x, fields, vb)
                            occ[p_i] = -1
                            occ[t_new] = it
                            pos[it] = t_new
                            for k in range(M):
                                f[k] = fn[k]
                            gcur = gn
                    else:
                        p_j = t_new
                        va = perm_var[it, p_i]
                        vb = perm_var[jt, p_j]
                        vc = perm_var[it, p_j]
                        vd = perm_var[jt, p_i]
                        _delta_swap(Js, fields, va, vb, vc, vd, df)
                        for k in range(M):
                            fn[k] = f[k] + df[k]
                        gn = _pbi(fn, lh, theta)
                        dE = gn - gcur
                        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                            _flip_all(Js, x, fields, va)
                            _flip_all(Js, x, fields, vb)
                            _flip_all(Js, x, fields, vc)
                            _flip_all(Js, x, fields, vd)
                            pos[it] = p_j
                            pos[jt] = p_i
                            occ[p_i] = jt
                            occ[p_j] = it
                            for k in range(M):
                                f[k] = fn[k]
                            gcur = gn
        # greedy polishing on the exact PBI value
        for _p in range(greedy_passes):
            improved = False
            for kk in range(n_free):
                i = free_idx[kk]
                for k in range(M):
                    fn[k] = f[k] + (1 - 2 * x[i]) * fields[k, i]
                gn = _pbi(fn, lh, theta)
                if gn < gcur - 1e-12:
                    _flip_all(Js, x, fields, i)
                    for k in range(M):
                        f[k] = fn[k]
                    gcur = gn
                    improved = True
            for g in range(n_grp):
                a = active[g]
                best = gcur
                bb = -1
                for kk in range(grp_ptr[g], grp_ptr[g + 1]):
                    v = grp_idx[kk]
                    if v == a:
                        continue
                    _delta_group(Js, fields, a, v, df)
                    for k in range(M):
                        fn[k] = f[k] + df[k]
                    gn = _pbi(fn, lh, theta)
                    if gn < best - 1e-12:
                        best = gn
                        bb = v
                if bb >= 0:
                    _delta_group(Js, fields, a, bb, df)
                    _flip_all(Js, x, fields, a)
                    _flip_all(Js, x, fields, bb)
                    active[g] = bb
                    for k in range(M):
                        f[k] += df[k]
                    gcur = _pbi(f, lh, theta)
                    improved = True
            for it in range(n_items):
                p_i = pos[it]
                best = gcur
                bt = -1
                for t in range(n_slots):
                    if t == p_i:
                        continue
                    jt = occ[t]
                    if jt == -1:
                        _delta_group(Js, fields, perm_var[it, p_i], perm_var[it, t], df)
                    else:
                        _delta_swap(Js, fields, perm_var[it, p_i], perm_var[jt, t],
                                    perm_var[it, t], perm_var[jt, p_i], df)
                    for k in range(M):
                        fn[k] = f[k] + df[k]
                    gn = _pbi(fn, lh, theta)
                    if gn < best - 1e-12:
                        best = gn
                        bt = t
                if bt >= 0:
                    jt = occ[bt]
                    if jt == -1:
                        _delta_group(Js, fields, perm_var[it, p_i], perm_var[it, bt], df)
                        _flip_all(Js, x, fields, perm_var[it, p_i])
                        _flip_all(Js, x, fields, perm_var[it, bt])
                        occ[p_i] = -1
                        occ[bt] = it
                        pos[it] = bt
                    else:
                        _delta_swap(Js, fields, perm_var[it, p_i], perm_var[jt, bt],
                                    perm_var[it, bt], perm_var[jt, p_i], df)
                        _flip_all(Js, x, fields, perm_var[it, p_i])
                        _flip_all(Js, x, fields, perm_var[jt, bt])
                        _flip_all(Js, x, fields, perm_var[it, bt])
                        _flip_all(Js, x, fields, perm_var[jt, p_i])
                        pos[it] = bt
                        pos[jt] = p_i
                        occ[p_i] = jt
                        occ[bt] = it
                    for k in range(M):
                        f[k] += df[k]
                    gcur = _pbi(f, lh, theta)
                    improved = True
            if not improved:
                break
        for i in range(n):
            Xout[r, i] = x[i]
        Gout[r] = gcur
    return Xout, Gout


def _random_moves(struct: VarStructure, x, rng, k):
    """k random constraint-preserving neighbours of x."""
    out = []
    for _ in range(k):
        y = x.copy()
        if struct.perm is not None and (not struct.groups or rng.random() < 0.6):
            m, T = struct.perm.shape
            a, b = rng.choice(m, 2, replace=False)
            pa = np.flatnonzero(y[struct.perm[a]])[0]
            pb = np.flatnonzero(y[struct.perm[b]])[0]
            y[struct.perm[a, pa]] = 0
            y[struct.perm[b, pb]] = 0
            y[struct.perm[a, pb]] = 1
            y[struct.perm[b, pa]] = 1
        elif struct.groups:
            g = struct.groups[rng.integers(len(struct.groups))]
            cur = g[y[g] == 1][0]
            new = rng.choice(g[g != cur])
            y[cur] = 0
            y[new] = 1
        out.append(y)
    return np.array(out)


def pbi_betas(nmodels, lam, theta, struct, n_sweeps, n_probe=24, n_moves=20, seed=0,
              p_hot=0.5, p_cold=1e-3, eps_dir=1e-3):
    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, float) + eps_dir
    lh = lam / np.linalg.norm(lam)
    X = struct.random_states(n_probe, rng)
    Y = np.vstack([_random_moves(struct, x, rng, n_moves) for x in X])
    Xr = np.repeat(X, n_moves, axis=0)

    def g(Z):
        Fz = np.column_stack([m.energy(Z) for m in nmodels])
        d1 = Fz @ lh
        return d1 + theta * np.sum((Fz - np.outer(d1, lh)) ** 2, 1)

    d = np.abs(g(Y) - g(Xr))
    d = d[d > 1e-9]
    if d.size == 0:
        return np.full(n_sweeps, 1.0)
    hot = np.quantile(d, 0.9)
    cold = max(np.quantile(d, 0.02), hot * 1e-6)
    return np.geomspace(np.log(1 / p_hot) / hot, np.log(1 / p_cold) / cold, n_sweeps)


def anneal_pbi(nmodels, lam, theta, struct: VarStructure, n_reads=48, n_sweeps=600, seed=0,
               init=None, greedy_passes=50, eps_dir=1e-3):
    """Anneal the exact PBI value of normalised quadratic models.

    Returns (X, g) sorted by g."""
    lam_e = np.asarray(lam, float) + eps_dir
    lh = lam_e / np.linalg.norm(lam_e)
    Js = np.ascontiguousarray(np.stack([m.J for m in nmodels]), dtype=np.float64)
    hs = np.ascontiguousarray(np.stack([m.h for m in nmodels]), dtype=np.float64)
    cs = np.array([m.c for m in nmodels], float)
    betas = pbi_betas(nmodels, lam, theta, struct, n_sweeps, seed=seed, eps_dir=eps_dir)
    if init is None:
        init_arr = np.zeros((1, struct.n), np.int8)
        has_init = False
    else:
        init_arr = np.ascontiguousarray(np.atleast_2d(init), dtype=np.int8)
        has_init = True
    X, G = _anneal_pbi_kernel(Js, hs, cs, lh, float(theta), betas, int(n_reads), int(seed),
                              struct.free, struct.grp_ptr, struct.grp_idx,
                              np.ascontiguousarray(struct.perm_arr), init_arr, has_init,
                              int(greedy_passes))
    o = np.argsort(G)
    return X[o], G[o]
