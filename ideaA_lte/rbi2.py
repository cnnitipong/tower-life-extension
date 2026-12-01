"""RBI engine v2: fatigue + ULS fracture under extreme storms + mid-term re-inspection.

Extends rbi.py (same Paris-law growth variable v = a^(-1/2), same calibration, same
common/individual randomness U, V_i, same lognormal defect a0).

ULS (cracked weld under an extreme storm), BS 7910 Option 1 failure assessment diagram:
  K_I = Y (sigma + sigma_res) sqrt(pi a),   K_r = K_I / K_mat,
  L_r = sigma / (f_y (1 - a/t)),            f(L_r) = (1 + L_r^2/2)^-1/2 (0.3 + 0.7 exp(-0.6 L_r^6)),
  failure if K_r >= f(L_r) or L_r >= L_r,max = (f_y + f_u) / (2 f_y).
  sigma = SCF_i * sigma_50,base * G * shape_i(z): G = largest storm moment in the extension
  relative to the 50-yr characteristic moment (Gumbel annual maxima, CoV 0.20, times a
  lognormal load-model factor, CoV 0.10).  sigma_res: as-welded 100 MPa, HFMI-treated 0;
  a bonded Fe-SMA patch carries 20 % of the extreme stress (factor 0.8 on sigma).
  The critical crack size a_cr(G) <= a_c then replaces a_c in the extension failure check.
  Option set: P['T1_set'] (e.g. 5, 7.5, 10 yr) makes the campaign time a decision,
  a = b + 6 r with r = 0 (no re-inspection) or the index of the time in T1_set.
  Simplification (conservative): the extension-maximum storm is applied to the largest crack
  of each segment (the crack at the segment end, i.e. just before the mid-term repair and at
  the end of the extension).  Past storms are not used to update (proof-load effect neglected,
  conservative); the past survival uses fatigue only.

Mid-term re-inspection (T1 = 7.5 yr into the 15-yr extension): cracks found are repaired
(fresh as-welded weld; an existing Fe-SMA patch is reinstated, HFMI is lost).  Through a
patch the POD is worse (x0 = 1.2 mm instead of 0.8 mm).

Options a = b + 6 r: b in rbi.OPTIONS (first campaign at T_now), r = 1 adds re-inspection.
All probabilities are integrated numerically over a quantile grid of a0.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

import rbi

OPTIONS = rbi.OPTIONS + [o + " | re-insp" for o in rbi.OPTIONS]
K = 12

PAR2 = dict(rbi.PAR)
PAR2.update(
    T1=7.5,                      # yr into the extension: mid-term campaign
    f_y=355.0, f_u=490.0, K_mat=100.0 * np.sqrt(1000.0),   # MPa, MPa sqrt(mm)
    Y_uls=1.12, sig_res_aw=100.0, sig_res_hfmi=0.0, patch_uls=0.8,
    sig50_frac=0.40,             # nominal base stress at the 50-yr storm / f_y
    cov_ann=0.20, cov_model=0.10,
    pod2_x0_patch=1.2,
    uls=True,
)

# a0 quantile grid
_Z = np.linspace(-8.5, 8.5, 1201)
_WZ = np.exp(-0.5 * _Z ** 2); _WZ /= _WZ.sum()


def v0_grid(P):
    return (P["a0_med"] * np.exp(P["a0_sig"] * _Z)) ** -0.5


# ------------------------------------------------------------------ storms
def g_distribution(P, n_fine=4000):
    """Grid (G values) and CDF of G = extension-max storm / 50-yr storm."""
    cov = P["cov_ann"]
    b_over_m = np.sqrt(6) / np.pi * cov
    y50 = -np.log(-np.log(1 - 1 / 50))
    m = 1.0 / (1 - 0.5772 * b_over_m + y50 * b_over_m)
    beta = b_over_m * m
    mu = m - 0.5772 * beta + beta * np.log(P["T_ext"])          # T_ext-year maximum
    zm = np.linspace(-6, 6, 121); wm = np.exp(-0.5 * zm ** 2); wm /= wm.sum()
    lnf = P["cov_model"] * zm - 0.5 * P["cov_model"] ** 2
    g = np.linspace(0.2, 3.0, n_fine)
    cdf = np.zeros_like(g)
    for f, w in zip(np.exp(lnf), wm):
        cdf += w * np.exp(-np.exp(-((g / f) - mu) / beta))
    return g, cdf


def g_nodes(P, nG=41):
    g, cdf = g_distribution(P)
    u = np.linspace(-6, 6, nG)
    w = np.exp(-0.5 * u ** 2); w /= w.sum()
    G = np.interp(ndtr(u), cdf, g)
    return G, w


def a_crit(sig, sres, t_mm, ac, P):
    """Smallest crack depth [mm] failing the FAD at stress sig (array), residual sres."""
    sig = np.asarray(sig, float)
    Lmax = (P["f_y"] + P["f_u"]) / (2 * P["f_y"])

    def fails(a):
        Lr = sig / (P["f_y"] * (1 - a / t_mm))
        Kr = P["Y_uls"] * (sig + sres) * np.sqrt(np.pi * a) / P["K_mat"]
        f = (1 + 0.5 * Lr ** 2) ** -0.5 * (0.3 + 0.7 * np.exp(-0.6 * Lr ** 6))
        return (Kr >= f) | (Lr >= Lmax)

    lo = np.full(sig.shape, 1e-6); hi = np.full(sig.shape, ac)
    ok_hi = fails(hi)
    f_lo = fails(lo)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = fails(mid)
        hi = np.where(fm, mid, hi); lo = np.where(fm, lo, mid)
    out = np.where(ok_hi, hi, ac)
    return np.where(f_lo, 1e-6, out)


def uls_shape(dets):
    import tower
    z = np.array([d["z"] for d in dets])
    W = tower.section(z)[2]
    W0 = tower.section(0.0)[2]
    return ((tower.H_HUB - z) / W) / (tower.H_HUB / W0)


# ------------------------------------------------------------------ core
def _path(w, rho, vce, X1, X2, reinsp, x0_2, P, fresh2):
    """Expected failure indicator of a crack with current v-value w (arrays broadcast)
    under growth multiplier rho, end threshold vce, and the mid-term campaign."""
    if not reinsp:
        return ((w - rho * (X1 + X2)) <= vce).astype(float)
    wm = w - rho * X1
    f1 = wm <= vce
    am = 1.0 / np.maximum(wm, 1e-12) ** 2
    det = 1.0 - 1.0 / (1.0 + (am / x0_2) ** P["pod_b"])
    fu = (wm - rho * X2) <= vce
    return np.where(f1, 1.0, (1 - det) * fu + det * fresh2)


def _detail_option(b, r, bonded, Xp, X1, X2, vc, vce, P, v0):
    """q (fail in extension AND survived past) and surv, arrays (ns, nG).

    vce: dict state -> array (1, nG, 1) end thresholds a_eff^(-1/2)."""
    hfmi = b in (2, 3); insp1 = b in (1, 3, 5); patch = b in (4, 5) and bonded
    rH, rF = P["r_H"] ** 3, P["r_F"] ** 3
    rho_p = rF if patch else 1.0
    st_p = "patch" if patch else "aw"
    x0_2 = P["pod2_x0_patch"] if b in (4, 5) else P["pod_x0"]
    w = v0 - Xp                                                # (ns,1,nv)
    surv = w > vc
    a_now = 1.0 / np.maximum(w, 1e-12) ** 2
    # mid-term repair -> fresh weld (patch kept, HFMI lost)
    if r:
        fresh2 = np.sum(_WZ * ((v0 - rho_p * X2) <= vce[st_p]), axis=-1, keepdims=True)
    else:
        fresh2 = 0.0
    # undetected (or not inspected) original crack
    if hfmi:
        eff = a_now <= P["a_H"]
        rho = np.where(eff, rH, 1.0)
        v_end = np.where(eff, vce["hfmi"], vce["aw"])
    else:
        rho, v_end = rho_p, vce[st_p]
    und = _path(w, rho, v_end, X1, X2, r, x0_2, P, fresh2)
    if insp1:
        det1 = 1.0 - 1.0 / (1.0 + (a_now / P["pod_x0"]) ** P["pod_b"])
        rho_rep = rH if hfmi else rho_p
        st_rep = "hfmi" if hfmi else st_p
        fr = np.sum(_WZ * _path(v0, rho_rep, vce[st_rep], X1, X2, r, x0_2, P, fresh2),
                    axis=-1, keepdims=True)
        tot = (1 - det1) * und + det1 * fr
    else:
        tot = und
    q = np.sum(_WZ * surv * tot, axis=-1)
    return q, np.sum(_WZ * surv, axis=-1)[:, :1]


def t1_set(P):
    """Mid-term campaign times offered as options (r = 1..len): P['T1_set'] or (P['T1'],)."""
    return tuple(P.get("T1_set") or (P["T1"],))


def n_options(P):
    return 6 * (1 + len(t1_set(P)))


def detail_tables(d_rate, t_mm, sig_uls_G, P, psi, ls):
    """q[a] (K, ns, nG) and surv (ns,) for one detail on the ln s grid ls."""
    ac = P["ac_frac"] * t_mm
    vc = ac ** -0.5
    v0 = v0_grid(P)[None, None, :]
    S = np.exp(ls)
    nG = sig_uls_G.size
    if P["uls"]:
        vce = {}
        for st, fac, sres in (("aw", 1.0, P["sig_res_aw"]), ("hfmi", 1.0, P["sig_res_hfmi"]),
                              ("patch", P["patch_uls"], P["sig_res_aw"])):
            vce[st] = (a_crit(fac * sig_uls_G, sres, t_mm, ac, P) ** -0.5)[None, :, None]
    else:
        vce = {st: np.full((1, nG, 1), vc) for st in ("aw", "hfmi", "patch")}
    Ts = t1_set(P)
    q = np.zeros((n_options(P), len(S), nG)); surv = np.zeros(len(S))
    for c0 in range(0, len(S), 24):
        sl = slice(c0, min(len(S), c0 + 24))
        s = S[sl][:, None, None]
        Xp = psi * s * d_rate * P["T_past"]
        for r in range(len(Ts) + 1):
            T1 = Ts[max(r - 1, 0)]
            X1 = psi * s * d_rate * T1; X2 = psi * s * d_rate * (P["T_ext"] - T1)
            for b in range(6):
                if b in (4, 5):
                    qb, sv = _detail_option(b, r, True, Xp, X1, X2, vc, vce, P, v0)
                    qd, _ = _detail_option(b, r, False, Xp, X1, X2, vc, vce, P, v0)
                    qq = (1 - P["p_db"]) * qb + P["p_db"] * qd
                else:
                    qq, sv = _detail_option(b, r, True, Xp, X1, X2, vc, vce, P, v0)
                q[b + 6 * r, sl] = qq
        surv[sl] = sv[:, 0]
    return q, surv


def build_tables(dvec, t_mm, dets, P=PAR2, psi=None, nU=121, nV=32, n_s=241, nG=41):
    if psi is None:
        psi, _ = rbi.calibrate_psi(P)
    sc, sb = P["sig_c"], P["sig_b"]
    ls = np.linspace(-8 * np.hypot(sc, sb), 8 * np.hypot(sc, sb), n_s)
    G, wG = g_nodes(P, nG)
    sig50 = P["sig50_frac"] * P["f_y"]
    shape = uls_shape(dets)
    U = np.linspace(-7, 7, nU)
    zv, wv = np.polynomial.hermite_e.hermegauss(nV); wv = wv / wv.sum()
    LS = sc * U[:, None] + sb * zv[None, :]
    n = len(dvec)
    K = n_options(P)
    qU = np.zeros((n, K, nU, nG)); sU = np.zeros((n, nU))
    for i in range(n):
        sig = dets[i]["SCF"] * sig50 * shape[i] * G
        q, sv = detail_tables(dvec[i], t_mm[i], sig, P, psi, ls)
        idx = np.clip(np.searchsorted(ls, LS) - 1, 0, n_s - 2)
        fr = (LS - ls[idx]) / (ls[idx + 1] - ls[idx])
        sU[i] = ((1 - fr) * sv[idx] + fr * sv[idx + 1]) @ wv
        for a in range(K):
            qa = q[a]                                           # ns x nG
            qi = (1 - fr)[..., None] * qa[idx] + fr[..., None] * qa[idx + 1]   # nU x nV x nG
            qU[i, a] = np.einsum("uvg,v->ug", qi, wv)
    p = qU / np.maximum(sU[:, None, :, None], 1e-300)
    phi = np.exp(-0.5 * U ** 2)
    logw = np.log(phi) + np.sum(np.log(np.maximum(sU, 1e-300)), axis=0)
    wU = np.exp(logw - logw.max()); wU /= wU.sum()
    w = (wU[:, None] * wG[None, :]).ravel()
    return dict(U=U, G=G, wU=wU, wG=wG, w=w, p=np.clip(p.reshape(n, K, -1), 0, 1), surv=sU, psi=psi,
                P=dict(P), sig50=sig50, shape=shape)


# ------------------------------------------------------------------ Monte Carlo check
def mc_check(dvec, t_mm, dets, psi, X, P=PAR2, N=2_000_000, seed=0, chunk=200_000):
    """Independent brute-force simulation of the same model for plans X (k x n, options 0..11)."""
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(X)
    n = len(dvec)
    ac = P["ac_frac"] * np.asarray(t_mm)
    vc = ac ** -0.5
    sig50 = P["sig50_frac"] * P["f_y"]
    shape = uls_shape(dets)
    SCF = np.array([d["SCF"] for d in dets])
    g, cdf = g_distribution(P)
    Ts = np.array(t1_set(P))
    fails = np.zeros(len(X)); n_surv = 0; done = 0
    lna = lambda m: P["a0_med"] * np.exp(P["a0_sig"] * rng.standard_normal((m, n)))
    while done < N:
        m = min(chunk, N - done); done += m
        U = rng.standard_normal((m, 1)); V = rng.standard_normal((m, n))
        s = np.exp(P["sig_c"] * U + P["sig_b"] * V)
        v0 = lna(m) ** -0.5
        Xp = psi * s * dvec * P["T_past"]
        keep = np.all(v0 - Xp > vc, axis=1)
        s, v0, Xp = s[keep], v0[keep], Xp[keep]
        mm = len(s); n_surv += mm
        Xr = psi * s * dvec                                  # growth per year
        Gs = np.interp(rng.random((mm, 1)), cdf, g)
        sig = SCF * sig50 * shape * Gs
        if P["uls"]:
            ve = {st: a_crit(fac * sig, sres, np.asarray(t_mm)[None, :], ac[None, :], P) ** -0.5
                  for st, fac, sres in (("aw", 1.0, P["sig_res_aw"]), ("hfmi", 1.0, P["sig_res_hfmi"]),
                                        ("patch", P["patch_uls"], P["sig_res_aw"]))}
        else:
            ve = {st: np.broadcast_to(vc, (mm, n)) for st in ("aw", "hfmi", "patch")}
        u_det1 = rng.random((mm, n)); u_det2 = rng.random((mm, n)); u_db = rng.random((mm, n))
        v_f1 = lna(mm) ** -0.5; v_f2 = lna(mm) ** -0.5; v_f3 = lna(mm) ** -0.5
        pod = lambda a, x0: 1.0 - 1.0 / (1.0 + (a / x0) ** P["pod_b"])
        w_now = v0 - Xp
        a_now = w_now ** -2.0
        for k, x in enumerate(X):
            x = np.asarray(x)[None, :]
            b = x % 6; r = x // 6
            T1 = Ts[np.maximum(r - 1, 0)]
            X1 = Xr * T1; X2 = Xr * (P["T_ext"] - T1)
            hfmi = np.isin(b, (2, 3)); insp1 = np.isin(b, (1, 3, 5)); pat = np.isin(b, (4, 5))
            bonded = pat & (u_db >= P["p_db"])
            rho_p = np.where(bonded, P["r_F"] ** 3, 1.0)
            vce_p = np.where(bonded, ve["patch"], ve["aw"])
            det1 = insp1 & (u_det1 < pod(a_now, P["pod_x0"]))
            # state after the first campaign
            w = np.where(det1, v_f1, w_now)
            hf_eff = hfmi & (det1 | (a_now <= P["a_H"]))
            rho = np.where(hf_eff, P["r_H"] ** 3, rho_p)
            vce = np.where(hf_eff, ve["hfmi"], vce_p)
            # segment 1
            wm = w - rho * X1
            fail = (wm <= vce) & (r >= 1)
            # mid-term campaign (only r == 1)
            x0_2 = np.where(pat, P["pod2_x0_patch"], P["pod_x0"])
            det2 = (r >= 1) & ~fail & (u_det2 < pod(np.maximum(wm, 1e-12) ** -2.0, x0_2))
            w2 = np.where(det2, v_f2, wm)
            rho2 = np.where(det2, rho_p, rho)
            vce2 = np.where(det2, vce_p, vce)
            # no re-inspection: single check at the end over the whole extension
            fail_end = (w2 - rho2 * X2) <= vce2
            fail = fail | fail_end
            fails[k] += np.any(fail, axis=1).sum()
    return fails / max(n_surv, 1), n_surv
