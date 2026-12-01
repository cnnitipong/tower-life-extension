"""Pareto utilities and quality indicators (all objectives minimised)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def _nd_mask_quadratic(F, unique=True):
    k = F.shape[0]
    order = np.lexsort(F.T[::-1])
    Fs = F[order]
    keep = np.ones(k, bool)
    for i in range(k):
        if not keep[i]:
            continue
        le = np.all(Fs[i] <= Fs[i + 1:], axis=1)
        lt = np.any(Fs[i] < Fs[i + 1:], axis=1)
        dom = le & lt
        if unique:
            dom |= np.all(Fs[i] == Fs[i + 1:], axis=1)
        keep[i + 1:] &= ~dom
    mask = np.zeros(k, bool)
    mask[order[keep]] = True
    return mask


def nd_mask(F, unique=True):
    """Boolean mask of non-dominated rows of F (k x M), minimisation.

    O(k log k) sweeps for M = 2 and M = 3 (staircase), quadratic otherwise.
    Duplicates keep a single representative when unique=True."""
    import bisect
    F = np.asarray(F, float)
    k = F.shape[0]
    if k == 0:
        return np.zeros(0, bool)
    M = F.shape[1]
    if M == 1:
        m = np.zeros(k, bool)
        m[np.argmin(F[:, 0])] = True
        return m
    if M > 3:
        if k > 20000:
            # cheap pre-filter on the first three objectives is not valid for M>3;
            # process in chunks: a point dominated within the full set is dropped
            pass
        return _nd_mask_quadratic(F, unique)
    order = np.lexsort(F.T[::-1])
    Fs = F[order]
    keep = np.zeros(k, bool)
    if M == 2:
        best = np.inf
        prev = None
        for i in range(k):
            f = Fs[i]
            if f[1] < best:
                keep[i] = True
                best = f[1]
                prev = f
            elif not unique and prev is not None and f[0] == prev[0] and f[1] == prev[1]:
                keep[i] = True
    else:
        # staircase of accepted (f2, f3) points: f2 increasing, f3 decreasing
        st2, st3 = [], []
        prev = None
        for i in range(k):
            f = Fs[i]
            if prev is not None and np.all(f == prev):
                if not unique and keep[i - 1]:
                    keep[i] = True
                continue
            j = bisect.bisect_right(st2, f[1]) - 1
            if j >= 0 and st3[j] <= f[2]:
                prev = f
                continue                      # dominated (f1 <= by sort order)
            keep[i] = True
            prev = f
            # insert and drop staircase points dominated in (f2, f3)
            pos = bisect.bisect_left(st2, f[1])
            end = pos
            while end < len(st2) and st3[end] >= f[2]:
                end += 1
            del st2[pos:end]
            del st3[pos:end]
            st2.insert(pos, f[1])
            st3.insert(pos, f[2])
    mask = np.zeros(k, bool)
    mask[order[keep]] = True
    return mask


def nd_front(F):
    F = np.asarray(F, float)
    return F[nd_mask(F)]


def hypervolume(F, ref):
    F = np.asarray(F, float)
    if F.size == 0:
        return 0.0
    F = F[np.all(F < ref, axis=1)]
    if F.size == 0:
        return 0.0
    F = nd_front(F)
    M = F.shape[1]
    if M == 2:
        o = np.argsort(F[:, 0])
        F = F[o]
        hv, prev = 0.0, ref[1]
        for f in F:
            hv += (ref[0] - f[0]) * (prev - f[1])
            prev = f[1]
        return float(hv)
    from pymoo.indicators.hv import HV
    return float(HV(ref_point=np.asarray(ref, float))(F))


def igd_plus(F, ref_front):
    F = np.asarray(F, float)
    R = np.asarray(ref_front, float)
    if F.size == 0:
        return np.inf
    d = np.maximum(F[None, :, :] - R[:, None, :], 0.0)       # |R| x |F| x M
    return float(np.sqrt((d ** 2).sum(2)).min(1).mean())


def coverage(A, B, rtol=1e-9):
    """C(A,B): fraction of B weakly dominated by some point of A."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if len(B) == 0:
        return 0.0
    if len(A) == 0:
        return 0.0
    tol = rtol * (1 + np.abs(B))[None, :, :]
    dom = np.all(A[:, None, :] <= B[None, :, :] + tol, axis=2).any(0)
    return float(dom.mean())


def supported_mask(front, tol=1e-9, wmin=1e-6):
    """Point p is supported iff it minimises some strictly positive weighted sum
    over the front (LP).  Unsupported points lie in non-convex regions and can
    never be produced by a weighted-sum scalarisation."""
    P = np.asarray(front, float)
    k, M = P.shape
    out = np.zeros(k, bool)
    span = P.max(0) - P.min(0)
    span[span == 0] = 1
    Pn = (P - P.min(0)) / span
    for i in range(k):
        # variables w (M) and t ; maximise t  s.t. w.(q - p) >= t  for all q
        D = Pn - Pn[i]
        c = np.zeros(M + 1)
        c[-1] = -1.0
        A_ub = np.hstack([-D, np.ones((k, 1))])
        b_ub = np.zeros(k)
        A_eq = np.zeros((1, M + 1))
        A_eq[0, :M] = 1
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                      bounds=[(wmin, None)] * M + [(None, None)], method="highs")
        out[i] = res.status == 0 and -res.fun >= -tol
    return out


def normalize(F, lo, hi):
    return (np.asarray(F, float) - lo) / np.maximum(np.asarray(hi) - np.asarray(lo), 1e-12)


def indicator_table(fronts: dict, ref_front, lo=None, hi=None, ref_pad=0.1):
    """HV / IGD+ / counts for each method on a common normalisation."""
    R = nd_front(ref_front)
    lo = R.min(0) if lo is None else lo
    hi = R.max(0) if hi is None else hi
    Rn = normalize(R, lo, hi)
    ref = np.ones(R.shape[1]) * (1 + ref_pad)
    sup = supported_mask(R) if len(R) > 1 else np.ones(len(R), bool)
    rows = {}
    hv_ref = hypervolume(Rn, ref)
    for name, F in fronts.items():
        F = nd_front(F) if len(F) else np.zeros((0, R.shape[1]))
        Fn = normalize(F, lo, hi)
        # which reference points were (exactly or nearly) reached
        if len(F):
            hit = np.zeros(len(R), bool)
            for j, r in enumerate(R):
                hit[j] = np.any(np.all(np.abs(F - r) <= 1e-9 * (1 + np.abs(r)), axis=1))
        else:
            hit = np.zeros(len(R), bool)
        rows[name] = dict(
            n_nd=len(F),
            HV=hypervolume(Fn, ref),
            HV_ratio=hypervolume(Fn, ref) / hv_ref if hv_ref > 0 else np.nan,
            IGDp=igd_plus(Fn, Rn),
            ref_hit=int(hit.sum()),
            ref_hit_supported=int((hit & sup).sum()),
            ref_hit_unsupported=int((hit & ~sup).sum()),
            C_ref_by_method=coverage(F, R) if len(F) else 0.0,
        )
    meta = dict(n_ref=len(R), n_ref_supported=int(sup.sum()), n_ref_unsupported=int((~sup).sum()),
                HV_ref=hv_ref, lo=lo.tolist(), hi=hi.tolist())
    return rows, meta
