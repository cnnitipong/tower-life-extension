from __future__ import annotations

import numpy as np


class QuadModel:
    __slots__ = ("n", "J", "h", "c")

    def __init__(self, n, J=None, h=None, c=0.0):
        self.n = int(n)
        self.J = np.zeros((n, n)) if J is None else np.asarray(J, dtype=float)
        self.h = np.zeros(n) if h is None else np.asarray(h, dtype=float).copy()
        self.c = float(c)

    def copy(self):
        return QuadModel(self.n, self.J.copy(), self.h.copy(), self.c)

    @property
    def is_linear(self):
        return not np.any(self.J)

    def __add__(self, other):
        if isinstance(other, (int, float, np.floating)):
            return QuadModel(self.n, self.J.copy(), self.h.copy(), self.c + float(other))
        return QuadModel(self.n, self.J + other.J, self.h + other.h, self.c + other.c)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, (int, float, np.floating)):
            return self + (-float(other))
        return QuadModel(self.n, self.J - other.J, self.h - other.h, self.c - other.c)

    def __mul__(self, s):
        s = float(s)
        return QuadModel(self.n, self.J * s, self.h * s, self.c * s)

    __rmul__ = __mul__

    def iadd(self, other, scale=1.0):
        self.J += scale * other.J
        self.h += scale * other.h
        self.c += scale * other.c
        return self

    @staticmethod
    def linear(a, alpha=0.0):
        a = np.asarray(a, float)
        return QuadModel(a.size, None, a.copy(), alpha)

    @staticmethod
    def from_upper(Q, lin=None, c=0.0):
        Q = np.asarray(Q, float)
        n = Q.shape[0]
        S = Q + Q.T
        h = np.diag(Q).copy()
        if lin is not None:
            h += lin
        np.fill_diagonal(S, 0.0)
        return QuadModel(n, S, h, c)

    def add_linear(self, a, alpha=0.0, scale=1.0):
        self.h += scale * np.asarray(a, float)
        self.c += scale * alpha
        return self

    def add_product(self, a, alpha, b, beta, scale=1.0):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        O = np.outer(a, b)
        S = O + O.T
        np.fill_diagonal(S, 0.0)
        self.J += scale * S
        self.h += scale * (a * b + alpha * b + beta * a)
        self.c += scale * alpha * beta
        return self

    def add_square(self, a, alpha=0.0, scale=1.0):
        return self.add_product(a, alpha, a, alpha, scale)

    def add_quadform(self, M, scale=1.0):
        M = np.asarray(M, float)
        S = M + M.T
        d = np.diag(M).copy()
        np.fill_diagonal(S, 0.0)
        self.J += scale * S
        self.h += scale * d
        return self

    def energy(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return 0.5 * np.einsum("ij,ij->i", X @ self.J, X) + X @ self.h + self.c

    def field(self, x):
        return self.h + self.J @ np.asarray(x, float)

    def linearize(self, x0):
        x0 = np.asarray(x0, float)
        a = self.field(x0)
        e0 = float(self.energy(x0)[0])
        return a, e0 - a @ x0

    def scale_range(self):
        return np.abs(self.h) + np.abs(self.J).sum(1)


def onehot_penalty(n, groups, P=1.0):
    m = QuadModel(n)
    for g in groups:
        g = np.asarray(g)
        a = np.zeros(n)
        a[g] = 1.0
        m.add_square(a, -1.0, P)
    return m


def atmost_one_penalty(n, groups, P=1.0):
    m = QuadModel(n)
    for g in groups:
        g = np.asarray(g)
        if g.size < 2:
            continue
        sub = np.ix_(g, g)
        block = np.full((g.size, g.size), P)
        np.fill_diagonal(block, 0.0)
        m.J[sub] += block
    return m


def equality_penalty(n, a, b, P=1.0):
    m = QuadModel(n)
    m.add_square(a, -b, P)
    return m


def unbalanced_ineq_penalty(n, a, b, l1, l2):
    a = np.asarray(a, float)
    m = QuadModel(n)
    m.add_linear(a, -b, scale=l1)
    m.add_square(-a, b, scale=l2)
    return m


def slack_ineq_penalty(n_x, a, b, P=1.0):
    a = np.asarray(a, float)
    if b <= 0:
        ns = 0
    else:
        ns = int(np.floor(np.log2(b))) + 1
    coeff = np.array([2.0 ** k for k in range(ns)])
    if ns:
        coeff[-1] = b - (2.0 ** (ns - 1) - 1)
    full = np.concatenate([a, coeff])
    m = QuadModel(n_x + ns)
    m.add_square(full, -b, P)
    return m, ns


def pad(model, n_new):
    if n_new == model.n:
        return model.copy()
    J = np.zeros((n_new, n_new))
    J[: model.n, : model.n] = model.J
    h = np.zeros(n_new)
    h[: model.n] = model.h
    return QuadModel(n_new, J, h, model.c)
