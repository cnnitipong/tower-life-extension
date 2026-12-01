"""Factorization-machine surrogates and multi-objective FMQA.

FMQA (Kitai et al., Phys. Rev. Research 2020) couples a factorization machine
-- whose prediction is exactly a QUBO -- with an annealer.  Here it is
extended to several objectives: black-box (OpenSees) objectives get an FM
surrogate, analytic objectives stay exact, and the acquisition step is a
W-QUBO or PBI-QUBO built on the surrogates for a rotating subset of
reference directions.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .anneal import VarStructure, anneal, unique_rows
from .pareto import nd_mask
from .qubo import QuadModel
from .scalarize import (eval_models, normalize_models, pbi_model, pbi_values,
                        wsum_model)

torch.set_num_threads(2)


class _FM(torch.nn.Module):
    def __init__(self, n, k, init_std=0.01):
        super().__init__()
        self.w0 = torch.nn.Parameter(torch.zeros(1))
        self.w = torch.nn.Parameter(torch.zeros(n))
        self.V = torch.nn.Parameter(torch.randn(n, k) * init_std)

    def forward(self, X):
        xv = X @ self.V
        inter = 0.5 * ((xv ** 2) - (X @ (self.V ** 2))).sum(1)
        return self.w0 + X @ self.w + inter


def train_fm(X, y, k=8, epochs=1500, lr=0.02, l2_w=1e-4, l2_v=1e-3, seed=0, n_models=3):
    """Ensemble-averaged FM; returns a QuadModel predicting y."""
    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.float64)
    mu, sd = y.mean(), y.std() + 1e-12
    ys = torch.tensor((y - mu) / sd, dtype=torch.float32)
    Xt = torch.tensor(X)
    n = X.shape[1]
    J = np.zeros((n, n))
    h = np.zeros(n)
    c = 0.0
    for e in range(n_models):
        torch.manual_seed(seed + 101 * e)
        fm = _FM(n, k)
        opt = torch.optim.Adam(fm.parameters(), lr=lr)
        for ep in range(epochs):
            opt.zero_grad()
            pred = fm(Xt)
            loss = ((pred - ys) ** 2).mean() + l2_w * (fm.w ** 2).sum() + l2_v * (fm.V ** 2).sum()
            loss.backward()
            opt.step()
        V = fm.V.detach().double().numpy()
        G = V @ V.T
        np.fill_diagonal(G, 0.0)
        J += G
        h += fm.w.detach().double().numpy()
        c += float(fm.w0.detach())
    J /= n_models
    h /= n_models
    c /= n_models
    return QuadModel(n, J * sd, h * sd, c * sd + mu)


def fm_r2(model: QuadModel, X, y):
    p = model.energy(X)
    return 1 - np.sum((p - y) ** 2) / np.sum((y - np.mean(y)) ** 2)


def mo_fmqa(evaluate, struct: VarStructure, M, exact_models: dict, X0, F0, budget,
            weights, method="W", batch=8, theta=5.0, n_reads=48, n_sweeps=600,
            fm_k=8, fm_epochs=1200, penalty=None, feasible=None, seq_iters=3, rho=0.05,
            seed=0, log=None, refit_every=1):
    """Multi-objective FMQA.

    evaluate(X) -> F (true objectives, k x M); exact_models: {obj_index: QuadModel}
    for analytically known objectives (others are learnt by FM).
    Returns X, F of all evaluated points plus a history list.
    """
    rng = np.random.default_rng(seed)
    n = struct.n
    X = np.asarray(X0, np.int8).copy()
    F = np.asarray(F0, float).copy()
    pen = penalty if penalty is not None else QuadModel(n)
    hist = []
    widx_cycle = rng.permutation(len(weights))
    cursor = 0
    it = 0
    models = None
    while len(X) < budget:
        t0 = time.time()
        if models is None or it % refit_every == 0:
            models = []
            r2 = []
            for k in range(M):
                if k in exact_models:
                    models.append(exact_models[k])
                    r2.append(1.0)
                else:
                    mdl = train_fm(X, F[:, k], k=fm_k, epochs=fm_epochs, seed=seed + it)
                    models.append(mdl)
                    r2.append(fm_r2(mdl, X, F[:, k]))
        ok = nd_mask(F)
        z_star = F.min(0)
        z_nad = F[ok].max(0)
        z_nad = np.where(z_nad - z_star < 1e-9, z_star + 1.0, z_nad)
        nm = normalize_models(models, z_star, z_nad)
        new = []
        tries = 0
        while len(new) < batch and tries < 4 * batch:
            w = weights[widx_cycle[cursor % len(weights)]]
            cursor += 1
            tries += 1
            if method == "W":
                H = wsum_model(nm, w).iadd(pen, 1.0)
                Xs, Es = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps,
                                seed=int(rng.integers(1 << 30)))
                score = eval_models(nm, Xs) @ w
            else:
                # sequential linearised PBI on the surrogates
                Fn_data = (F - z_star) / (z_nad - z_star)
                g_data = pbi_values(Fn_data, w, theta)
                x0 = X[np.argmin(g_data)].astype(float)
                pool = []
                for s in range(seq_iters):
                    H = pbi_model(nm, w, theta, x0=x0, rho=rho).iadd(pen, 1.0 + theta)
                    Xs, Es = anneal(H, struct, n_reads=n_reads, n_sweeps=n_sweeps,
                                    seed=int(rng.integers(1 << 30)))
                    pool.append(Xs)
                    Fn = eval_models(nm, Xs)
                    g = pbi_values(Fn, w, theta)
                    x0 = Xs[np.argmin(g)].astype(float)
                Xs = np.vstack(pool)
                score = pbi_values(eval_models(nm, Xs), w, theta)
            if feasible is not None:
                okf = feasible(Xs)
                Xs, score = Xs[okf], score[okf]
            order = np.argsort(score)
            for j in order:
                cand = Xs[j]
                if any((cand == q).all() for q in new):
                    continue
                if (X == cand).all(1).any():
                    continue
                new.append(cand.copy())
                break
        if not new:  # exploration fallback
            new = list(struct.random_states(batch, rng))
        Xn = np.array(new, np.int8)
        Fn_true = evaluate(Xn)
        X = np.vstack([X, Xn])
        F = np.vstack([F, Fn_true])
        it += 1
        rec = dict(it=it, n_eval=len(X), r2=r2, t=time.time() - t0)
        hist.append(rec)
        if log:
            log(rec)
    return X, F, hist
