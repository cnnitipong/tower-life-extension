"""Binary quadratic models (QUBO) used by every case study.

Energy convention (x in {0,1}^n):

    E(x) = 0.5 * x^T J x + h^T x + c

with J symmetric and zero on the diagonal, so the coefficient of x_i x_j (i<j)
is J[i, j].  Linear terms absorb x_i^2 = x_i.
"""
from __future__ import annotations

import numpy as np


class QuadModel:
    __slots__ = ("n", "J", "h", "c")

    def __init__(self, n, J=None, h=None, c=0.0):
        self.n = int(n)
        self.J = np.zeros((n, n)) if J is None else np.asarray(J, dtype=float)
        self.h = np.zeros(n) if h is None else np.asarray(h, dtype=float).copy()
        self.c = float(c)

    # ------------------------------------------------------------------ basics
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

    # ----------------------------------------------------------- constructors
    @staticmethod
    def linear(a, alpha=0.0):
        a = np.asarray(a, float)
        return QuadModel(a.size, None, a.copy(), alpha)

    @staticmethod
    def from_upper(Q, lin=None, c=0.0):
        """From a general matrix Q meaning sum_{i,j} Q_ij x_i x_j (any triangle)."""
        Q = np.asarray(Q, float)
        n = Q.shape[0]
        S = Q + Q.T
        h = np.diag(Q).copy()
        if lin is not None:
            h += lin
        np.fill_diagonal(S, 0.0)
        return QuadModel(n, S, h, c)

    # ------------------------------------------------------------- algebra
    def add_linear(self, a, alpha=0.0, scale=1.0):
        self.h += scale * np.asarray(a, float)
        self.c += scale * alpha
        return self

    def add_product(self, a, alpha, b, beta, scale=1.0):
        """Add scale * (a.x + alpha) * (b.x + beta)."""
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
        """Add scale * x^T M x for a general (not necessarily symmetric) M."""
        M = np.asarray(M, float)
        S = M + M.T
        d = np.diag(M).copy()
        np.fill_diagonal(S, 0.0)
        self.J += scale * S
        self.h += scale * d
        return self

    # ------------------------------------------------------------ evaluation
    def energy(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return 0.5 * np.einsum("ij,ij->i", X @ self.J, X) + X @ self.h + self.c

    def field(self, x):
        """Discrete gradient: change of E when x_i goes 0->1 holding the rest."""
        return self.h + self.J @ np.asarray(x, float)

    def linearize(self, x0):
        """First-order model exact for every single-bit flip about x0.

        Returns (a, alpha) with E(x) ~= a.x + alpha.
        """
        x0 = np.asarray(x0, float)
        a = self.field(x0)
        e0 = float(self.energy(x0)[0])
        return a, e0 - a @ x0

    def scale_range(self):
        """Largest single-flip energy change bound (used for penalty sizing)."""
        return np.abs(self.h) + np.abs(self.J).sum(1)


# --------------------------------------------------------------- penalties
def onehot_penalty(n, groups, P=1.0):
    """P * sum_g (sum_{i in g} x_i - 1)^2 ; zero iff each group is one-hot."""
    m = QuadModel(n)
    for g in groups:
        g = np.asarray(g)
        a = np.zeros(n)
        a[g] = 1.0
        m.add_square(a, -1.0, P)
    return m


def atmost_one_penalty(n, groups, P=1.0):
    """P * sum_g sum_{i<j in g} x_i x_j ; zero iff at most one bit per group."""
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
    """P * (a.x - b)^2."""
    m = QuadModel(n)
    m.add_square(a, -b, P)
    return m


def unbalanced_ineq_penalty(n, a, b, l1, l2):
    """Slack-free penalty for a.x <= b (Montanez-Barrera et al., 2022):
    -l1*(b - a.x) + l2*(b - a.x)^2 ."""
    a = np.asarray(a, float)
    m = QuadModel(n)
    m.add_linear(a, -b, scale=l1)            # -l1*(b - a.x) = l1*(a.x - b)
    m.add_square(-a, b, scale=l2)           # l2*(b - a.x)^2
    return m


def slack_ineq_penalty(n_x, a, b, P=1.0):
    """Exact a.x <= b (a, b non-negative integers) with binary slack bits.

    Returns (model over n_x + n_s variables, n_s)."""
    a = np.asarray(a, float)
    if b <= 0:
        ns = 0
    else:
        ns = int(np.floor(np.log2(b))) + 1
    coeff = np.array([2.0 ** k for k in range(ns)])
    if ns:
        coeff[-1] = b - (2.0 ** (ns - 1) - 1)   # bounded-coefficient encoding
    full = np.concatenate([a, coeff])
    m = QuadModel(n_x + ns)
    m.add_square(full, -b, P)
    return m, ns


def pad(model, n_new):
    """Embed model in a larger variable space (extra vars appended)."""
    if n_new == model.n:
        return model.copy()
    J = np.zeros((n_new, n_new))
    J[: model.n, : model.n] = model.J
    h = np.zeros(n_new)
    h[: model.n] = model.h
    return QuadModel(n_new, J, h, model.c)
