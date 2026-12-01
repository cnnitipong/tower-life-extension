"""Simulated annealing for QUBO with constraint-preserving moves.

Emulates what quantum-inspired digital annealers (e.g. Fujitsu DA) offer
natively:
  * free bits          -> single-bit Metropolis flips
  * one-hot groups     -> "1-way one-hot" moves (move the active bit)
  * assignment blocks  -> "2-way one-hot" moves (swap two items / move an item
                          to an empty slot), keeping a (partial) permutation.
The energy change of any k-bit move is evaluated in O(k^2) from cached local
fields  f = h + J x,  and only accepted moves pay the O(n) field update.

A plain penalty-only single-flip SA (dwave-samplers) is used elsewhere as
the hardware-agnostic reference.
"""
from __future__ import annotations

import itertools

import numpy as np
from numba import njit, prange

from .qubo import QuadModel


class VarStructure:
    """Describes which variables form one-hot groups / assignment blocks."""

    def __init__(self, n, groups=None, perm=None):
        self.n = int(n)
        self.groups = [np.asarray(g, np.int64) for g in (groups or [])]
        self.perm = None if perm is None else np.asarray(perm, np.int64)  # items x slots
        used = np.zeros(n, bool)
        for g in self.groups:
            used[g] = True
        if self.perm is not None:
            used[self.perm.ravel()] = True
        self.free = np.flatnonzero(~used).astype(np.int64)
        if self.groups:
            sizes = [g.size for g in self.groups]
            self.grp_ptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
            self.grp_idx = np.concatenate(self.groups).astype(np.int64)
        else:
            self.grp_ptr = np.zeros(1, np.int64)
            self.grp_idx = np.zeros(0, np.int64)
        self.perm_arr = self.perm if self.perm is not None else np.zeros((0, 1), np.int64)

    def random_states(self, k, rng):
        X = np.zeros((k, self.n), np.int8)
        for r in range(k):
            X[r, self.free] = rng.random(self.free.size) < 0.5
            for g in self.groups:
                X[r, rng.choice(g)] = 1
            if self.perm is not None:
                m, T = self.perm.shape
                slots = rng.permutation(T)[:m]
                X[r, self.perm[np.arange(m), slots]] = 1
        return X

    def is_feasible(self, X):
        X = np.atleast_2d(X)
        ok = np.ones(X.shape[0], bool)
        for g in self.groups:
            ok &= X[:, g].sum(1) == 1
        if self.perm is not None:
            P = X[:, self.perm]                       # k x m x T
            ok &= (P.sum(2) == 1).all(1)
            ok &= (P.sum(1) <= 1).all(1)
        return ok


@njit(cache=True)
def _energy(J, h, x):
    n = h.shape[0]
    e = 0.0
    for i in range(n):
        if x[i]:
            e += h[i]
            for j in range(i + 1, n):
                if x[j]:
                    e += J[i, j]
    return e


@njit(cache=True)
def _flip(J, x, field, i):
    d = 1 - 2 * x[i]
    x[i] += d
    n = field.shape[0]
    for j in range(n):
        field[j] += d * J[i, j]


@njit(parallel=True, cache=True)
def _anneal_kernel(J, h, betas, n_reads, seed, free_idx, grp_ptr, grp_idx,
                   perm_var, init, has_init, greedy_passes):
    n = h.shape[0]
    n_free = free_idx.shape[0]
    n_grp = grp_ptr.shape[0] - 1
    n_items = perm_var.shape[0] if perm_var.shape[1] > 1 or perm_var.shape[0] > 0 else 0
    n_slots = perm_var.shape[1]
    if perm_var.shape[0] == 0:
        n_items = 0
    Xout = np.zeros((n_reads, n), np.int8)
    Eout = np.zeros(n_reads)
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
        # derived bookkeeping (repair if needed)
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
        field = h.copy()
        for i in range(n):
            if x[i]:
                for j in range(n):
                    field[j] += J[i, j]
        # ------------------------------------------------------------ anneal
        for b in range(betas.shape[0]):
            beta = betas[b]
            for _m in range(total):
                u = np.random.random() * total
                if u < n_free:
                    i = free_idx[int(np.random.random() * n_free)]
                    dE = (1 - 2 * x[i]) * field[i]
                    if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                        _flip(J, x, field, i)
                elif u < n_free + n_grp:
                    g = int(np.random.random() * n_grp)
                    s = grp_ptr[g + 1] - grp_ptr[g]
                    if s < 2:
                        continue
                    a = active[g]
                    k = int(np.random.random() * (s - 1))
                    bvar = grp_idx[grp_ptr[g] + k]
                    if bvar == a:
                        bvar = grp_idx[grp_ptr[g] + s - 1]
                    dE = -field[a] + field[bvar] - J[a, bvar]
                    if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                        _flip(J, x, field, a)
                        _flip(J, x, field, bvar)
                        active[g] = bvar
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
                        dE = -field[va] + field[vb] - J[va, vb]
                        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                            _flip(J, x, field, va)
                            _flip(J, x, field, vb)
                            occ[p_i] = -1
                            occ[t_new] = it
                            pos[it] = t_new
                    else:
                        p_j = t_new
                        va = perm_var[it, p_i]
                        vb = perm_var[jt, p_j]
                        vc = perm_var[it, p_j]
                        vd = perm_var[jt, p_i]
                        dE = (-field[va] - field[vb] + field[vc] + field[vd]
                              + J[va, vb] - J[va, vc] - J[va, vd]
                              - J[vb, vc] - J[vb, vd] + J[vc, vd])
                        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                            _flip(J, x, field, va)
                            _flip(J, x, field, vb)
                            _flip(J, x, field, vc)
                            _flip(J, x, field, vd)
                            pos[it] = p_j
                            pos[jt] = p_i
                            occ[p_i] = jt
                            occ[p_j] = it
        # ------------------------------------------------- greedy polishing
        for _p in range(greedy_passes):
            improved = False
            for k in range(n_free):
                i = free_idx[k]
                if (1 - 2 * x[i]) * field[i] < -1e-12:
                    _flip(J, x, field, i)
                    improved = True
            for g in range(n_grp):
                a = active[g]
                best = 0.0
                bb = -1
                for k in range(grp_ptr[g], grp_ptr[g + 1]):
                    v = grp_idx[k]
                    if v == a:
                        continue
                    dE = -field[a] + field[v] - J[a, v]
                    if dE < best - 1e-12:
                        best = dE
                        bb = v
                if bb >= 0:
                    _flip(J, x, field, a)
                    _flip(J, x, field, bb)
                    active[g] = bb
                    improved = True
            for it in range(n_items):
                p_i = pos[it]
                best = 0.0
                bt = -1
                for t in range(n_slots):
                    if t == p_i:
                        continue
                    jt = occ[t]
                    if jt == -1:
                        va = perm_var[it, p_i]
                        vb = perm_var[it, t]
                        dE = -field[va] + field[vb] - J[va, vb]
                    else:
                        va = perm_var[it, p_i]
                        vb = perm_var[jt, t]
                        vc = perm_var[it, t]
                        vd = perm_var[jt, p_i]
                        dE = (-field[va] - field[vb] + field[vc] + field[vd]
                              + J[va, vb] - J[va, vc] - J[va, vd]
                              - J[vb, vc] - J[vb, vd] + J[vc, vd])
                    if dE < best - 1e-12:
                        best = dE
                        bt = t
                if bt >= 0:
                    jt = occ[bt]
                    if jt == -1:
                        _flip(J, x, field, perm_var[it, p_i])
                        _flip(J, x, field, perm_var[it, bt])
                        occ[p_i] = -1
                        occ[bt] = it
                        pos[it] = bt
                    else:
                        _flip(J, x, field, perm_var[it, p_i])
                        _flip(J, x, field, perm_var[jt, bt])
                        _flip(J, x, field, perm_var[it, bt])
                        _flip(J, x, field, perm_var[jt, p_i])
                        pos[it] = bt
                        pos[jt] = p_i
                        occ[p_i] = jt
                        occ[bt] = it
                    improved = True
            if not improved:
                break
        for i in range(n):
            Xout[r, i] = x[i]
        Eout[r] = _energy(J, h, x)
    return Xout, Eout


def auto_betas(model: QuadModel, struct: VarStructure, n_sweeps, rng=None,
               p_hot=0.5, p_cold=1e-3, n_probe=16):
    """Geometric beta schedule from sampled move energy changes."""
    rng = np.random.default_rng(0) if rng is None else rng
    X = struct.random_states(n_probe, rng)
    dEs = []
    for x in X:
        f = model.field(x)
        if struct.free.size:
            i = struct.free
            dEs.append(np.abs((1 - 2 * x[i]) * f[i]))
        for g in struct.groups:
            a = g[x[g] == 1][0]
            others = g[g != a]
            dEs.append(np.abs(-f[a] + f[others] - model.J[a, others]))
        if struct.perm is not None:
            m, T = struct.perm.shape
            for it in range(min(m, 12)):
                p = np.flatnonzero(x[struct.perm[it]])[0]
                for t in range(T):
                    if t != p:
                        va, vb = struct.perm[it, p], struct.perm[it, t]
                        dEs.append(np.array([abs(f[vb] - f[va])]))
    d = np.concatenate(dEs)
    d = d[d > 1e-9]
    if d.size == 0:
        return np.full(n_sweeps, 1.0)
    hot = np.quantile(d, 0.9)
    cold = max(np.quantile(d, 0.02), hot * 1e-6)
    b0 = np.log(1 / p_hot) / hot
    b1 = np.log(1 / p_cold) / cold
    return np.geomspace(b0, b1, n_sweeps)


def anneal(model: QuadModel, struct: VarStructure | None = None, n_reads=64,
           n_sweeps=1000, seed=0, init=None, betas=None, greedy_passes=50,
           beta_scale=1.0, start_frac=None):
    """Run SA; returns (X int8 [n_reads x n], E float [n_reads]) sorted by E.

    start_frac: for warm starts, skip this fraction of the hot end of the
    schedule (default 0.6 when init is given, else 0)."""
    struct = struct or VarStructure(model.n)
    if betas is None:
        if start_frac is None:
            start_frac = 0.6 if init is not None else 0.0
        full = auto_betas(model, struct, int(n_sweeps / max(1e-9, 1 - start_frac)))
        betas = full[int(start_frac * len(full)):] * beta_scale
    J = np.ascontiguousarray(model.J, dtype=np.float64)
    h = np.ascontiguousarray(model.h, dtype=np.float64)
    if init is None:
        init_arr = np.zeros((1, model.n), np.int8)
        has_init = False
    else:
        init_arr = np.ascontiguousarray(np.atleast_2d(init), dtype=np.int8)
        has_init = True
    X, E = _anneal_kernel(J, h, np.asarray(betas, float), int(n_reads), int(seed),
                          struct.free, struct.grp_ptr, struct.grp_idx,
                          np.ascontiguousarray(struct.perm_arr), init_arr, has_init,
                          int(greedy_passes))
    E = E + model.c
    o = np.argsort(E)
    return X[o], E[o]


def unique_rows(X, E=None):
    _, idx = np.unique(X, axis=0, return_index=True)
    idx = np.sort(idx)
    if E is None:
        return X[idx]
    return X[idx], E[idx]


def enumerate_feasible(struct: VarStructure, limit=2_000_000):
    """All feasible states of a (small) structured space."""
    choices = []
    for g in struct.groups:
        choices.append([("g", g, k) for k in range(g.size)])
    free_states = list(itertools.product([0, 1], repeat=struct.free.size))
    count = len(free_states)
    for g in struct.groups:
        count *= g.size
    if struct.perm is not None:
        m, T = struct.perm.shape
        perms = list(itertools.permutations(range(T), m))
        count *= len(perms)
    else:
        perms = [()]
    if count > limit:
        raise ValueError(f"{count} states exceed limit")
    out = np.zeros((count, struct.n), np.int8)
    r = 0
    grp_iter = itertools.product(*[range(g.size) for g in struct.groups])
    for gsel in grp_iter:
        for p in perms:
            for fs in free_states:
                x = out[r]
                for g, k in zip(struct.groups, gsel):
                    x[g[k]] = 1
                if struct.perm is not None:
                    x[struct.perm[np.arange(len(p)), list(p)]] = 1
                x[struct.free] = fs
                r += 1
    return out
