"""Genetic-algorithm solver for structured binary problems (square assignment
block + one-hot groups), used as a classical alternative to annealing in the
acquisition step (ablation).

Individuals are kept in their natural encoding (an order of the items and one
choice per one-hot group) so every individual is feasible; the objective is
any callable mapping binary states (k x n) to values (k,), for example a
QuadModel energy or an exact PBI value.  Operators: tournament selection,
order crossover (OX) on the order, uniform crossover on the choices,
inversion and swap mutation on the order, random reset on the choices,
and (mu + lambda) survival with duplicate removal.
"""
from __future__ import annotations

import numpy as np

from .anneal import VarStructure


def _ox(a, b, rng):
    n = len(a)
    s, e = np.sort(rng.choice(n, 2, replace=False))
    don = a[s:e + 1]
    st = set(don.tolist())
    rest = [v for v in b if v not in st]
    return np.concatenate([rest[:s], don, rest[s:]]).astype(np.int64)


class StructCodec:
    def __init__(self, struct: VarStructure):
        assert struct.perm is not None and struct.perm.shape[0] == struct.perm.shape[1]
        assert struct.free.size == 0
        self.s = struct
        self.T = struct.perm.shape[1]
        self.groups = struct.groups
        self.sizes = np.array([g.size for g in self.groups], np.int64)

    def encode(self, O, C):
        k = O.shape[0]
        X = np.zeros((k, self.s.n), np.int8)
        rows = np.arange(k)[:, None]
        X[rows, self.s.perm[O, np.arange(self.T)[None, :]]] = 1
        for g, grp in enumerate(self.groups):
            X[np.arange(k), grp[C[:, g]]] = 1
        return X

    def random(self, k, rng):
        O = np.array([rng.permutation(self.T) for _ in range(k)], np.int64)
        C = (rng.random((k, len(self.groups))) * self.sizes[None, :]).astype(np.int64)
        return O, C


def ga_minimize(objective, struct: VarStructure, rng, pop=100, gens=200, pc=0.9, p_inv=0.4,
                p_swap=0.4, tour=2, return_k=48):
    """Minimise objective over the structured space; returns (X, values) sorted."""
    cod = StructCodec(struct)
    G = len(cod.groups)
    O, C = cod.random(pop, rng)
    val = objective(cod.encode(O, C))
    for _ in range(gens):
        cand = rng.integers(pop, size=(pop, tour))
        win = cand[np.arange(pop), np.argmin(val[cand], 1)]
        PO, PC = O[win].copy(), C[win].copy()
        for i in range(0, pop - 1, 2):
            if rng.random() < pc:
                a, b = PO[i].copy(), PO[i + 1].copy()
                PO[i], PO[i + 1] = _ox(a, b, rng), _ox(b, a, rng)
                if G:
                    m = rng.random(G) < 0.5
                    ca, cb = PC[i].copy(), PC[i + 1].copy()
                    PC[i, m], PC[i + 1, m] = cb[m], ca[m]
        for i in range(pop):
            if rng.random() < p_inv:
                s, e = np.sort(rng.choice(cod.T, 2, replace=False))
                PO[i, s:e + 1] = PO[i, s:e + 1][::-1]
            if rng.random() < p_swap:
                s, e = rng.choice(cod.T, 2, replace=False)
                PO[i, [s, e]] = PO[i, [e, s]]
            if G:
                m = rng.random(G) < 1.0 / G
                if m.any():
                    PC[i, m] = (rng.random(m.sum()) * cod.sizes[m]).astype(np.int64)
        pv = objective(cod.encode(PO, PC))
        AO, AC, AV = np.vstack([O, PO]), np.vstack([C, PC]), np.concatenate([val, pv])
        key = np.hstack([AO, AC])
        _, uidx = np.unique(key, axis=0, return_index=True)
        uidx = uidx[np.argsort(AV[uidx])][:pop]
        if len(uidx) < pop:             # refill with random individuals
            RO, RC = cod.random(pop - len(uidx), rng)
            O = np.vstack([AO[uidx], RO])
            C = np.vstack([AC[uidx], RC])
            val = np.concatenate([AV[uidx], objective(cod.encode(RO, RC))])
        else:
            O, C, val = AO[uidx], AC[uidx], AV[uidx]
    o = np.argsort(val)[:return_k]
    return cod.encode(O[o], C[o]), val[o]
