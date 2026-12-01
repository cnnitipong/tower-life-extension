"""Risk-based inspection / retrofit probabilities for tower fatigue details.

Fracture mechanics (Paris law, m = 3, constant geometry factor) gives, with
v = a^(-1/2),
        v(t) = v0 - X(t),     X(t) = psi * s * kappa * d_i * t,
so a crack fails (a >= a_c) once v(t) <= a_c^(-1/2).  d_i is the S-N
utilisation rate of detail i (per year, FAT-normalised), kappa scales the load
model so that the governing detail has D(20 yr) = 1 at the design site, and psi
is calibrated so that a detail with D(20 yr) = 1 has a median fatigue life of
50 yr (S-N mean curve = design curve + 2 sd of log10 N = 0.2 -> factor 2.5).

Random variables
  a0  ~ LN(median 0.10 mm, sigma_ln 0.60)       initial weld-toe defect, per detail
        (dispersion chosen so that the total scatter of ln(life) is 0.55:
         S-N test scatter sd(log10 N) = 0.2 plus load-model uncertainty)
  ln s = sigma_c U + sigma_b V_i                U common (Paris C of the tower's
                                                welds + load model), V_i individual
                                                (local geometry / SCF)
Conditional on U the details are independent, so for every intervention option
a and every quadrature node U_k we compute p_i(a | U_k) = P(fail in extension |
survived the past, U_k).  The survival of all details is also used to update U.

Options (one per detail):
  0 none
  1 inspect (MPI/PAUT), repair (grind and re-weld) if a crack is found
  2 HFMI treatment without inspection (effective only if current a <= a_H)
  3 inspect + repair, then HFMI
  4 bonded Fe-SMA prestressed patch (stress-range factor r_F, debond prob p_db)
  5 inspect + repair, then Fe-SMA patch
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

OPTIONS = ["none", "insp", "hfmi", "insp+hfmi", "fesma", "insp+fesma"]

PAR = dict(
    a0_med=0.10, a0_sig=0.60,   # mm, lognormal initial defect depth
    ac_frac=0.5,           # a_c = 0.5 t
    sig_c=float(np.hypot(0.25, 3 * 0.10)),   # common: Paris C (CoV 0.25) and load model (CoV 0.10)^3
    sig_b=3 * 0.08,        # individual: local stress factor (CoV 0.08)^3
    pod_x0=0.8, pod_b=1.5, # POD(a) = 1 - 1/(1 + (a/x0)^b)   (MPI/PAUT in air)
    a_H=1.0, r_H=0.70,     # HFMI: effective for cracks <= 1 mm, stress-range factor 0.70
    r_F=0.60, p_db=0.05,   # Fe-SMA patch: effective stress-range factor 0.60, debond prob 0.05
    T_past=20.0, T_ext=15.0,
    life_median=50.0,      # yr, median life of a detail with D(20 yr) = 1
)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)


from scipy.special import ndtr  # noqa: E402


def Fv(v, mu):
    """P(V0 <= v) for V0 = a0^(-1/2), a0 ~ LN(median mu[0], sigma mu[1])."""
    v = np.asarray(v, float)
    m, sg = mu
    with np.errstate(divide="ignore"):
        return ndtr((np.log(m) + 2 * np.log(np.maximum(v, 1e-300))) / sg)


def fv(v, mu):
    m, sg = mu
    z = (np.log(m) + 2 * np.log(v)) / sg
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) * 2 / (sg * v)


def pod(a, P=PAR):
    return 1.0 - 1.0 / (1.0 + (np.maximum(a, 0) / P["pod_x0"]) ** P["pod_b"])


def _int(lo, hi, Xp, mu, weight, P=PAR):
    """int_lo^hi g(v) f_v(v) dv, g = POD(a_now) ('pod') or 1 - POD ('miss');
    a_now = (v - Xp)^-2.  Gauss-Legendre in log v.  Arrays broadcast."""
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    ok = hi > lo * (1 + 1e-12)
    lo_ = np.log(np.maximum(lo, 1e-9)); hi_ = np.log(np.maximum(hi, lo * (1 + 1e-12)))
    half = 0.5 * (hi_ - lo_)[..., None]
    mid = 0.5 * (hi_ + lo_)[..., None]
    lv = mid + half * _GL_X
    v = np.exp(lv)
    a_now = 1.0 / np.maximum(v - np.asarray(Xp)[..., None], 1e-12) ** 2
    g = pod(a_now, P)
    if weight == "miss":
        g = 1.0 - g
    val = np.sum(_GL_W * g * fv(v, mu) * v, axis=-1) * half[..., 0]
    return np.where(ok, val, 0.0)


def _int_split(lo, hi, Xp, mu, weight, P=PAR, n_split=6):
    """Composite version (log-spaced panels) for long intervals."""
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    edges = [lo * (hi / np.maximum(lo, 1e-12)) ** (k / n_split) for k in range(n_split + 1)]
    return sum(_int(edges[k], edges[k + 1], Xp, mu, weight, P) for k in range(n_split))


def joint_tables(Xp, Xe, ac, P=PAR):
    """For arrays Xp, Xe (same shape) return surv and q[a] = P(fail_ext & surv).

    Xp = growth variable accumulated in the past, Xe = in the extension (no action)."""
    mu = (P["a0_med"], P["a0_sig"])
    vc = ac ** -0.5
    vp = vc + Xp
    surv = 1.0 - Fv(vp, mu)
    vH = Xp + P["a_H"] ** -0.5
    rH, rF = P["r_H"] ** 3, P["r_F"] ** 3

    def none(rho):
        return Fv(vp + rho * Xe, mu) - Fv(vp, mu)

    vmax = Xp + 200.0                                   # a_now = 2.5e-5 mm: POD ~ 0
    Pdet = _int_split(vp, vmax, Xp, mu, "pod", P)

    def Prep(rho):
        return Fv(vc + rho * Xe, mu)

    def insp(rho_u, rho_r):
        return _int_split(vp, vp + rho_u * Xe, Xp, mu, "miss", P) + Pdet * Prep(rho_r)

    # HFMI blind
    up1 = np.minimum(vH, vp + Xe)
    hf = (Fv(up1, mu) - Fv(vp, mu)) + np.maximum(0.0, Fv(vp + rH * Xe, mu) - Fv(vH, mu))
    # inspect + HFMI
    ihf = (_int_split(vp, up1, Xp, mu, "miss", P)
           + _int_split(vH, np.maximum(vH, vp + rH * Xe), Xp, mu, "miss", P)
           + Pdet * Prep(rH))
    fe = (1 - P["p_db"]) * none(rF) + P["p_db"] * none(1.0)
    ife = (1 - P["p_db"]) * insp(rF, rF) + P["p_db"] * insp(1.0, 1.0)
    q = np.stack([none(1.0), insp(1.0, 1.0), hf, ihf, fe, ife])
    return surv, np.maximum(q, 0.0), Pdet


# ------------------------------------------------------------ calibration
def calibrate_psi(P=PAR, t_mm=34.7):
    """psi such that a detail with D(20 yr) = 1 has median life 50 yr (all randomness)."""
    ac = P["ac_frac"] * t_mm
    sig = np.hypot(P["sig_c"], P["sig_b"])
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()

    def pf(psi, T):
        X = psi * np.exp(sig * z) * (1 / 20) * T
        return np.sum(w * Fv(ac ** -0.5 + X, (P["a0_med"], P["a0_sig"])))

    psi = brentq(lambda p: pf(p, P["life_median"]) - 0.5, 1e-4, 1e3)
    # implied scatter of ln(life): quantiles of the life distribution
    Ts = np.geomspace(1, 1e4, 4000)
    F = np.array([pf(psi, T) for T in Ts])
    q16, q84 = np.interp([0.1587, 0.8413], F, np.log(Ts))
    return psi, dict(sd_ln_life=(q84 - q16) / 2, pf20=pf(psi, 20.0), pf35=pf(psi, 35.0))


# ------------------------------------------------------------ instance build
def build_tables(dvec, t_mm, P=PAR, nU=401, nV=48, n_s=1601, psi=None):
    """Per-detail conditional probabilities on a grid of the common variable U.

    dvec : S-N utilisation rate per year (already scaled by kappa), t_mm thickness.
    Returns dict with U nodes, posterior weights w (given all survived),
    p[i, a, k] = P(fail_i in extension | option a, U_k, survived), survival etc.
    """
    if psi is None:
        psi, _ = calibrate_psi(P)
    dvec = np.asarray(dvec, float)
    ac = P["ac_frac"] * np.asarray(t_mm, float)
    sc, sb = P["sig_c"], P["sig_b"]
    ls = np.linspace(-9 * np.hypot(sc, sb), 9 * np.hypot(sc, sb), n_s)
    S = np.exp(ls)
    n = len(dvec)
    surv_s = np.zeros((n, n_s)); q_s = np.zeros((n, 6, n_s)); pdet_s = np.zeros((n, n_s))
    for i in range(n):
        Xp = psi * S * dvec[i] * P["T_past"]
        Xe = psi * S * dvec[i] * P["T_ext"]
        surv_s[i], q_s[i], pdet_s[i] = joint_tables(Xp, Xe, ac[i], P)
    U = np.linspace(-8, 8, nU)
    zv, wv = np.polynomial.hermite_e.hermegauss(nV)
    wv = wv / wv.sum()
    LS = sc * U[:, None] + sb * zv[None, :]                       # nU x nV
    surv_U = np.zeros((n, nU)); q_U = np.zeros((n, 6, nU)); pdet_U = np.zeros((n, nU))
    for i in range(n):
        surv_U[i] = np.interp(LS, ls, surv_s[i]) @ wv
        pdet_U[i] = np.interp(LS, ls, pdet_s[i]) @ wv
        for a in range(6):
            q_U[i, a] = np.interp(LS, ls, q_s[i, a]) @ wv
    p = q_U / np.maximum(surv_U[:, None, :], 1e-300)
    phi = np.exp(-0.5 * U ** 2)
    logw = np.log(phi) + np.sum(np.log(np.maximum(surv_U, 1e-300)), axis=0)
    w = np.exp(logw - logw.max()); w /= w.sum()
    w0 = phi / phi.sum()
    return dict(U=U, w=w, w_prior=w0, p=np.clip(p, 0, 1), surv=surv_U, pdet=pdet_U / np.maximum(surv_U, 1e-300),
                psi=psi, P=dict(P))


# ------------------------------------------------------------ risk measures
def psys_exact(tab, X):
    """Exact series-system P(any detail fails in the extension) for plans X (k x n ints)."""
    X = np.atleast_2d(X)
    p, w = tab["p"], tab["w"]
    n = p.shape[0]
    out = np.zeros(len(X))
    for r, x in enumerate(X):
        pi = p[np.arange(n), x, :]                         # n x nU
        out[r] = np.sum(w * (1 - np.prod(1 - pi, axis=0)))
    return out


def risk_terms(tab):
    """First-order S1 coefficients s1[i,a] and second-order S2 coefficients
    s2[i,a,j,b] = E_U[p_i(a|U) p_j(b|U)] (i<j)."""
    p, w = tab["p"], tab["w"]
    s1 = np.einsum("iak,k->ia", p, w)
    s2 = np.einsum("iak,jbk,k->iajb", p, p, w)
    return s1, s2


def mc_check(tab_args, X, N=2_000_000, seed=0, P=PAR, chunk=250_000):
    """Brute-force Monte Carlo of P(any fail in ext | all survived) for plans X.

    tab_args = (dvec, t_mm, psi).  Samples U, V_i, a0_i, inspection outcomes,
    debonding, repaired-weld defects; conditions on survival by rejection."""
    dvec, t_mm, psi = tab_args
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(X)
    n = len(dvec)
    ac = P["ac_frac"] * np.asarray(t_mm)
    vc = ac ** -0.5
    fails = np.zeros(len(X)); n_surv = 0
    done = 0
    while done < N:
        m = min(chunk, N - done); done += m
        U = rng.standard_normal((m, 1)); V = rng.standard_normal((m, n))
        s = np.exp(P["sig_c"] * U + P["sig_b"] * V)
        a0 = P["a0_med"] * np.exp(P["a0_sig"] * rng.standard_normal((m, n)))
        v0 = a0 ** -0.5
        Xp = psi * s * dvec * P["T_past"]; Xe = psi * s * dvec * P["T_ext"]
        surv_all = np.all(v0 - Xp > vc, axis=1)
        v0, Xp, Xe = v0[surv_all], Xp[surv_all], Xe[surv_all]
        mm = v0.shape[0]; n_surv += mm
        a_now = (v0 - Xp) ** -2.0
        det = rng.random((mm, n)) < pod(a_now, P)
        debond = rng.random((mm, n)) < P["p_db"]
        v_rep = (P["a0_med"] * np.exp(P["a0_sig"] * rng.standard_normal((mm, n)))) ** -0.5
        for r, x in enumerate(X):
            x = np.asarray(x)
            insp = np.isin(x, (1, 3, 5))[None, :]
            hfmi = np.isin(x, (2, 3))[None, :]
            fes = np.isin(x, (4, 5))[None, :]
            repaired = insp & det
            # stress multiplier on Xe
            rho = np.ones((mm, n))
            hf_eff = hfmi & (repaired | (a_now <= P["a_H"]))
            rho = np.where(hf_eff, P["r_H"] ** 3, rho)
            rho = np.where(fes & ~debond, P["r_F"] ** 3, rho)
            v_start = np.where(repaired, v_rep, v0 - Xp)
            fail = (v_start - rho * Xe) <= vc
            fails[r] += np.any(fail, axis=1).sum()
    return fails / max(n_surv, 1), n_surv
