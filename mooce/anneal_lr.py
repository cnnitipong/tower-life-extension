"""Simulated annealing for large structured QUBOs: sparse couplings + low-rank term.

    E(x) = c + h.x + 1/2 x^T J x + theta * sum_kl Pm_kl (a_k.x + al_k)(a_l.x + al_l)

J is a symmetric scipy.sparse matrix (zero diagonal); the low-rank part carries the
PBI-QUBO distance term d2^2 (dense in x but of rank <= M), so a PBI-QUBO with
thousands of variables never needs an n x n array.  Moves are the same as in
mooce.anneal (single flips of free bits, 1-way one-hot moves inside groups) and the
energy change of a move is exact.  Intra-group couplings must be zero in J (true
for the planning models here; checked at construction).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from .anneal import VarStructure


class SparseLR:
    def __init__(self, n, J=None, h=None, c=0.0, A=None, alpha=None, Pm=None, theta=0.0):
        self.n = int(n)
        self.J = sp.csr_matrix((n, n)) if J is None else sp.csr_matrix(J)
        self.h = np.zeros(n) if h is None else np.asarray(h, float).copy()
        self.c = float(c)
        self.A = np.zeros((0, n)) if A is None else np.atleast_2d(np.asarray(A, float))
        self.alpha = np.zeros(len(self.A)) if alpha is None else np.asarray(alpha, float)
        self.Pm = np.zeros((len(self.A), len(self.A))) if Pm is None else np.asarray(Pm, float)
        self.theta = float(theta)

    def copy(self):
        return SparseLR(self.n, self.J.copy(), self.h, self.c, self.A.copy(), self.alpha.copy(), self.Pm.copy(),
                        self.theta)

    def iadd(self, other, scale=1.0):
        """Add a SparseLR without low-rank part (or scale * one)."""
        self.J = (self.J + scale * other.J).tocsr()
        self.h = self.h + scale * other.h
        self.c += scale * other.c
        if len(other.A):
            if len(self.A):
                raise ValueError("only one low-rank part supported")
            self.A, self.alpha, self.Pm, self.theta = other.A.copy(), other.alpha.copy(), other.Pm.copy(), \
                other.theta * scale
        return self

    def energy(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        e = 0.5 * np.einsum("ij,ij->i", np.asarray(self.J @ X.T).T, X) + X @ self.h + self.c
        if len(self.A):
            S = X @ self.A.T + self.alpha
            e = e + self.theta * np.einsum("ik,kl,il->i", S, self.Pm, S)
        return e

    def field(self, x):
        """Sparse-part field h + J x (the low-rank part is linearised separately)."""
        return self.h + self.J @ np.asarray(x, float)

    def linearize(self, x0):
        if len(self.A):
            raise ValueError("linearize only for models without low-rank part")
        a = self.field(x0)
        return a, float(self.energy(x0)[0]) - a @ np.asarray(x0, float)


@njit(cache=True)
def _lr(S, Pm):
    v = 0.0
    M = S.shape[0]
    for k in range(M):
        for l in range(M):
            v += Pm[k, l] * S[k] * S[l]
    return v


@njit(cache=True)
def _flip(ip, ix, dv, x, fs, S, A, i):
    d = 1 - 2 * x[i]
    x[i] += d
    for p in range(ip[i], ip[i + 1]):
        fs[ix[p]] += d * dv[p]
    for k in range(S.shape[0]):
        S[k] += d * A[k, i]


@njit(cache=True)
def _dE_single(fs, S, A, Pm, theta, x, i, S2):
    d = 1 - 2 * x[i]
    dE = d * fs[i]
    if S.shape[0] > 0:
        for k in range(S.shape[0]):
            S2[k] = S[k] + d * A[k, i]
        dE += theta * (_lr(S2, Pm) - _lr(S, Pm))
    return dE


@njit(cache=True)
def _dE_move(fs, S, A, Pm, theta, a, b, S2):
    dE = -fs[a] + fs[b]
    if S.shape[0] > 0:
        for k in range(S.shape[0]):
            S2[k] = S[k] - A[k, a] + A[k, b]
        dE += theta * (_lr(S2, Pm) - _lr(S, Pm))
    return dE


@njit(parallel=True, cache=True)
def _kernel(ip, ix, dv, h, A, alpha, Pm, theta, betas, n_reads, seed, free_idx, grp_ptr, grp_idx,
            init, has_init, greedy_passes):
    n = h.shape[0]
    n_free = free_idx.shape[0]
    n_grp = grp_ptr.shape[0] - 1
    M = A.shape[0]
    Xout = np.zeros((n_reads, n), np.int8)
    total = n_free + n_grp
    for r in prange(n_reads):
        np.random.seed(seed + 7919 * r)
        x = np.zeros(n, np.int8)
        active = np.zeros(max(n_grp, 1), np.int64)
        S2 = np.zeros(M)
        if has_init:
            for i in range(n):
                x[i] = init[r % init.shape[0], i]
        else:
            for k in range(n_free):
                x[free_idx[k]] = 1 if np.random.random() < 0.5 else 0
            for g in range(n_grp):
                s = grp_ptr[g + 1] - grp_ptr[g]
                x[grp_idx[grp_ptr[g] + int(np.random.random() * s)]] = 1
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
        fs = h.copy()
        S = alpha.copy()
        for i in range(n):
            if x[i]:
                for p in range(ip[i], ip[i + 1]):
                    fs[ix[p]] += dv[p]
                for k in range(M):
                    S[k] += A[k, i]
        for bi in range(betas.shape[0]):
            beta = betas[bi]
            for _m in range(total):
                u = np.random.random() * total
                if u < n_free:
                    i = free_idx[int(np.random.random() * n_free)]
                    dE = _dE_single(fs, S, A, Pm, theta, x, i, S2)
                    if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                        _flip(ip, ix, dv, x, fs, S, A, i)
                else:
                    g = int(np.random.random() * n_grp)
                    s = grp_ptr[g + 1] - grp_ptr[g]
                    if s < 2:
                        continue
                    a = active[g]
                    k = int(np.random.random() * (s - 1))
                    b = grp_idx[grp_ptr[g] + k]
                    if b == a:
                        b = grp_idx[grp_ptr[g] + s - 1]
                    dE = _dE_move(fs, S, A, Pm, theta, a, b, S2)
                    if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                        _flip(ip, ix, dv, x, fs, S, A, a)
                        _flip(ip, ix, dv, x, fs, S, A, b)
                        active[g] = b
        for _p in range(greedy_passes):
            improved = False
            for k in range(n_free):
                i = free_idx[k]
                if _dE_single(fs, S, A, Pm, theta, x, i, S2) < -1e-12:
                    _flip(ip, ix, dv, x, fs, S, A, i)
                    improved = True
            for g in range(n_grp):
                a = active[g]
                best = 0.0
                bb = -1
                for k in range(grp_ptr[g], grp_ptr[g + 1]):
                    v = grp_idx[k]
                    if v == a:
                        continue
                    dE = _dE_move(fs, S, A, Pm, theta, a, v, S2)
                    if dE < best - 1e-12:
                        best = dE
                        bb = v
                if bb >= 0:
                    _flip(ip, ix, dv, x, fs, S, A, a)
                    _flip(ip, ix, dv, x, fs, S, A, bb)
                    active[g] = bb
                    improved = True
            if not improved:
                break
        for i in range(n):
            Xout[r, i] = x[i]
    return Xout


def _check_groups(J, struct):
    Jc = J.tocsr()
    for g in struct.groups[:200]:
        if Jc[g][:, g].nnz:
            raise ValueError("intra-group couplings are not supported")


def move_deltas(model: SparseLR, struct: VarStructure, X):
    """Exact energy changes of every 1-way move / free flip of states X (for beta schedules)."""
    out = []
    for x in X:
        fs = model.field(x)
        S = x @ model.A.T + model.alpha if len(model.A) else None
        lr = (lambda S_: model.theta * S_ @ model.Pm @ S_) if S is not None else None
        if struct.free.size:
            i = struct.free
            d = 1 - 2 * x[i]
            v = d * fs[i]
            if lr is not None:
                S2 = S[None, :] + d[:, None] * model.A[:, i].T
                v = v + model.theta * np.einsum("ik,kl,il->i", S2, model.Pm, S2) - lr(S)
            out.append(np.abs(v))
        for g in struct.groups:
            a = g[x[g] == 1][0]
            o = g[g != a]
            v = -fs[a] + fs[o]
            if lr is not None:
                S2 = S[None, :] - model.A[:, a][None, :] + model.A[:, o].T
                v = v + model.theta * np.einsum("ik,kl,il->i", S2, model.Pm, S2) - lr(S)
            out.append(np.abs(v))
    d = np.concatenate(out)
    return d[d > 1e-12]


def betas_for(model, struct, n_sweeps, rng=None, p_hot=0.5, p_cold=1e-3, n_probe=8):
    rng = np.random.default_rng(0) if rng is None else rng
    d = move_deltas(model, struct, struct.random_states(n_probe, rng))
    if d.size == 0:
        return np.full(n_sweeps, 1.0)
    hot = np.quantile(d, 0.9)
    cold = max(np.quantile(d, 0.02), hot * 1e-6)
    return np.geomspace(np.log(1 / p_hot) / hot, np.log(1 / p_cold) / cold, n_sweeps)


def anneal_lr(model: SparseLR, struct: VarStructure, n_reads=16, n_sweeps=600, seed=0, init=None,
              greedy_passes=50, start_frac=None, check=True):
    """SA on a SparseLR model; returns (X, E) sorted by E."""
    if check:
        _check_groups(model.J, struct)
    if start_frac is None:
        start_frac = 0.6 if init is not None else 0.0
    full = betas_for(model, struct, int(n_sweeps / max(1e-9, 1 - start_frac)))
    betas = full[int(start_frac * len(full)):]
    J = model.J.tocsr()
    J.sort_indices()
    if init is None:
        init_arr, has_init = np.zeros((1, model.n), np.int8), False
    else:
        init_arr, has_init = np.ascontiguousarray(np.atleast_2d(init), dtype=np.int8), True
    X = _kernel(J.indptr.astype(np.int64), J.indices.astype(np.int64), J.data.astype(np.float64),
                model.h.astype(np.float64), np.ascontiguousarray(model.A, dtype=np.float64),
                model.alpha.astype(np.float64), np.ascontiguousarray(model.Pm, dtype=np.float64),
                float(model.theta), np.asarray(betas, float), int(n_reads), int(seed), struct.free,
                struct.grp_ptr, struct.grp_idx, init_arr, has_init, int(greedy_passes))
    E = model.energy(X)
    o = np.argsort(E)
    return X[o], E[o]
