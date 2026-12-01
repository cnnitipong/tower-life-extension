"""Onshore wind turbine tower: OpenSees modal model and spectral fatigue loads.

Tower: NREL 5-MW reference onshore tower (Jonkman et al. 2009, NREL/TP-500-38060):
  height 87.6 m, hub height 90 m, base D = 6.00 m, t = 35.1 mm (FAST distributed properties;
  the report table lists 27 mm), top D = 3.87 m, t = 24.7 mm (linear taper), E = 210 GPa, rho = 8500 kg/m3
  (effective density incl. paint, bolts, welds), RNA mass 350 t.
  Reference first fore-aft frequency (FAST, land-based): 0.324 Hz.

Fatigue details (24): base flange weld, two door-opening edges, 19 girth welds,
two section-flange welds.  For each detail the annual cycle sum

    omega_i = sum_cycles  (SCF_i * dsigma)^3        [MPa^3 per year]

is computed in the frequency domain:
  * wind speed bins 3..25 m/s, Weibull (A, k), 12 direction sectors (wind rose),
  * thrust fluctuation  S_T(f) = (dT/dU)^2 chi(f) S_u(f),  Kaimal S_u (IEC 61400-1),
    rotor-averaging admittance chi(f) = 1 / (1 + (f D_rot / U)^(4/3)),
  * base-to-top moment transfer by modal superposition of the OpenSees fore-aft
    modes (mode-acceleration form: exact static part + dynamic modal inertia),
  * Dirlik rainflow-range distribution of the stress process -> E[S^3] and the
    peak rate, so omega = (cycles per year) * E[S^3],
  * direction: the stress at circumferential angle theta from a moment in
    sector direction theta_s is scaled by cos(theta - theta_s); the critical
    angle is the one with the largest omega (door edges have a fixed angle).
The S-N utilisation is  D_i(year) = omega_i / (2e6 * FAT_i^3)  (single slope m=3).
"""
from __future__ import annotations

import numpy as np

H_TOWER = 87.6
H_HUB = 90.0
D_ROT = 126.0
M_RNA = 350_000.0
E_STEEL = 210e9
RHO = 8500.0
F1_REF = 0.324          # Hz, Jonkman et al. (2009), land-based tower first fore-aft
F2_REF = 2.90           # Hz, idem second fore-aft


def geometry(z):
    s = np.asarray(z, float) / H_TOWER
    D = 6.0 + (3.87 - 6.0) * s
    t = 0.0351 + (0.0247 - 0.0351) * s
    return D, t


def section(z):
    D, t = geometry(z)
    A = np.pi * (D - t) * t
    I = np.pi / 8 * (D - t) ** 3 * t
    W = I / (D / 2)
    return A, I, W


# ---------------------------------------------------------------- OpenSees
def modal(n_el=48, n_modes=3):
    import openseespy.opensees as ops
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    zn = np.linspace(0, H_TOWER, n_el + 1)
    for k, z in enumerate(zn):
        ops.node(k + 1, 0.0, float(z))
    ops.fix(1, 1, 1, 1)
    ops.geomTransf("Linear", 1)
    mass = np.zeros(n_el + 1)
    for e in range(n_el):
        zm = 0.5 * (zn[e] + zn[e + 1])
        A, I, _ = section(zm)
        ops.element("elasticBeamColumn", e + 1, e + 1, e + 2, float(A), E_STEEL, float(I), 1)
        m = RHO * A * (zn[e + 1] - zn[e])
        mass[e] += m / 2
        mass[e + 1] += m / 2
    mass[-1] += M_RNA
    for k in range(n_el + 1):
        if k > 0:
            ops.mass(k + 1, float(mass[k]), float(mass[k]), 1e-6)
    lam = ops.eigen("-fullGenLapack", n_modes)  # small model; robust solver
    om = np.sqrt(np.array(lam))
    phi = np.zeros((n_modes, n_el + 1))
    for j in range(n_modes):
        for k in range(n_el + 1):
            phi[j, k] = ops.nodeEigenvector(k + 1, j + 1, 1)
    # static check: unit tip load -> tip deflection
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(n_el + 1, 1.0e6, 0.0, 0.0)
    ops.system("BandGeneral"); ops.numberer("RCM"); ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    ops.analyze(1)
    tip = ops.nodeDisp(n_el + 1, 1)
    ops.wipe()
    # keep only fore-aft bending modes (horizontal participation)
    keep = [j for j in range(n_modes) if np.abs(phi[j]).max() > 1e-12]
    return dict(z=zn, m=mass, omega=om[keep], phi=phi[keep], tip_1MN=tip)


def tip_deflection_analytic(P=1.0e6, n=4000):
    """Unit-load method check for the tapered cantilever."""
    z = np.linspace(0, H_TOWER, n)
    _, I, _ = section(z)
    M = P * (H_TOWER - z)
    return np.trapezoid(M * (H_TOWER - z) / (E_STEEL * I), z)


# ---------------------------------------------------------------- loads
# NREL 5-MW steady thrust curve (approximate, from Jonkman et al. 2009 Fig. 9-1)
_U = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 11.4, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25])
_T = np.array([40, 100, 160, 230, 310, 400, 500, 610, 720, 760, 650, 560, 510, 470, 440, 420, 400, 385,
               370, 360, 350, 340, 335, 330]) * 1e3


def thrust(U):
    return np.interp(U, _U, _T)


def dthrust(U, floor=15e3):
    """Effective thrust sensitivity |dT/dU| (smoothed), N per m/s."""
    du = 0.5
    g = np.abs(thrust(U + du) - thrust(U - du)) / (2 * du)
    return np.maximum(g, floor)


def kaimal(f, U, Iref):
    sig = Iref * (0.75 * U + 5.6)                  # IEC 61400-1 NTM
    L = 8.1 * 42.0                                 # IEC: Lu = 8.1 Lambda1, Lambda1 = 42 m
    return sig ** 2 * 4 * L / U / (1 + 6 * f * L / U) ** (5 / 3)


def moment_transfer(md, z, f, zeta=(0.05, 0.02, 0.02)):
    """Complex moment at heights z per unit top (hub) force: (len(f), len(z))."""
    zn, m, om, phi = md["z"], md["m"], md["omega"], md["phi"]
    w = 2 * np.pi * f
    Hs = np.zeros((len(f), len(z)), complex)
    Hs += (H_HUB - z)[None, :]
    for k in range(len(om)):
        p = phi[k] / phi[k][-1]                    # normalise to top
        Mk = np.sum(m * p ** 2)
        G = np.array([np.sum(m[zn > zz] * p[zn > zz] * (zn[zn > zz] - zz)) for zz in z])
        zk = zeta[k] if k < len(zeta) else 0.02
        den = Mk * (om[k] ** 2 - w ** 2 + 2j * zk * om[k] * w)
        Hs += (w ** 2 / den)[:, None] * G[None, :]
    return Hs


def dirlik_moments_ES3(f, S):
    """Dirlik (1985): returns (peak rate per s, E[S^3]) for a one-sided stress PSD S(f)."""
    m0 = np.trapezoid(S, f); m1 = np.trapezoid(f * S, f)
    m2 = np.trapezoid(f ** 2 * S, f); m4 = np.trapezoid(f ** 4 * S, f)
    if m0 <= 0:
        return 0.0, 0.0
    xm = m1 / m0 * np.sqrt(m2 / m4)
    g = m2 / np.sqrt(m0 * m4)
    D1 = 2 * (xm - g ** 2) / (1 + g ** 2)
    R = (g - xm - D1 ** 2) / (1 - g - D1 + D1 ** 2)
    D2 = (1 - g - D1 + D1 ** 2) / (1 - R)
    D3 = 1 - D1 - D2
    Q = 1.25 * (g - D3 - D2 * R) / D1
    Z = np.linspace(0, 12, 6001)                   # range / (2 sqrt(m0))
    p = (D1 / Q * np.exp(-Z / Q) + D2 * Z / R ** 2 * np.exp(-Z ** 2 / (2 * R ** 2))
         + D3 * Z * np.exp(-Z ** 2 / 2))
    p /= np.trapezoid(p, Z)
    ES3 = (2 * np.sqrt(m0)) ** 3 * np.trapezoid(Z ** 3 * p, Z)
    nu_p = np.sqrt(m4 / m2)
    return nu_p, ES3


# ---------------------------------------------------------------- details
def details():
    """24 fatigue details: name, kind, z [m], FAT [MPa], SCF, fixed angle (deg or None),
    section (1 lower, 2 mid, 3 upper)."""
    out = [dict(name="base flange", kind="flange", z=0.3, FAT=71.0, SCF=1.15, ang=None)]
    out.append(dict(name="door edge L", kind="door", z=2.2, FAT=90.0, SCF=1.60, ang=200.0 - 11.5))
    out.append(dict(name="door edge R", kind="door", z=2.2, FAT=90.0, SCF=1.60, ang=200.0 + 11.5))
    zg = [k * H_TOWER / 20 for k in range(1, 20)]
    zf = [29.2, 58.4]
    for z in sorted(zg + zf):
        if z in zf:
            out.append(dict(name=f"flange z={z:.1f}", kind="flange", z=z, FAT=71.0, SCF=1.20, ang=None))
        else:
            out.append(dict(name=f"girth z={z:.1f}", kind="girth", z=z, FAT=71.0, SCF=1.10, ang=None))
    for d in out:
        d["sec"] = 1 if d["z"] < 29.2 + 1e-6 else (2 if d["z"] < 58.4 + 1e-6 else 3)
        if d["kind"] == "flange" and d["z"] > 1:
            d["sec"] = 1 if abs(d["z"] - 29.2) < 1e-6 else 2   # flange accessed from the lower section's top platform
        D, t = geometry(d["z"])
        d["D"], d["t_mm"] = float(D), float(t * 1e3)
    return out


SITES = {
    # Weibull scale A and shape k at hub height, IEC reference turbulence intensity
    "A": dict(A=11.3, k=2.0, Iref=0.16),          # IEC class I-A (V_ave = 10 m/s)
    "B": dict(A=9.6, k=2.0, Iref=0.14),           # IEC class II-B (V_ave = 8.5 m/s)
    "W": dict(A=9.6, k=2.0, Iref=0.18),           # class II site with wake-added turbulence
}
ROSE = np.array([0.04, 0.04, 0.05, 0.06, 0.07, 0.09, 0.12, 0.15, 0.13, 0.10, 0.08, 0.07])  # 0,30,..,330 deg


def annual_omega(site="A", md=None, availability=0.97, n_theta=72):
    """Annual sum of (SCF * stress range)^3 [MPa^3] at the critical point of each detail."""
    md = md or modal()
    S = SITES[site]
    dets = details()
    z = np.array([d["z"] for d in dets])
    W = section(z)[2]
    f = np.linspace(0.005, 4.0, 4000)
    Hz = moment_transfer(md, z, f)
    U = np.arange(3.0, 25.01, 1.0)
    cdf = lambda u: 1 - np.exp(-(u / S["A"]) ** S["k"])
    pU = cdf(U + 0.5) - cdf(U - 0.5)
    hours = 8766.0 * availability
    om_dir = np.zeros(len(dets))                  # omnidirectional (all from one sector)
    for u, pu in zip(U, pU):
        chi = 1.0 / (1.0 + (f * D_ROT / u) ** (4 / 3))
        ST = dthrust(u) ** 2 * chi * kaimal(f, u, S["Iref"])
        for i, d in enumerate(dets):
            Ss = (d["SCF"] / W[i] / 1e6) ** 2 * np.abs(Hz[:, i]) ** 2 * ST    # MPa^2/Hz
            nu, ES3 = dirlik_moments_ES3(f, Ss)
            om_dir[i] += pu * hours * 3600 * nu * ES3
    th = np.deg2rad(np.arange(12) * 30.0)
    out = []
    for i, d in enumerate(dets):
        if d["ang"] is not None:
            ang = np.deg2rad(d["ang"])
            fac = np.sum(ROSE * np.abs(np.cos(ang - th)) ** 3)
        else:
            cand = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
            fac = max(np.sum(ROSE * np.abs(np.cos(a - th)) ** 3) for a in cand)
        out.append(om_dir[i] * fac)
    return np.array(out), dets


if __name__ == "__main__":
    md = modal()
    print("f [Hz]:", md["omega"] / 2 / np.pi, "ref", F1_REF, F2_REF)
    print("tip defl 1 MN: OpenSees", md["tip_1MN"], "analytic", tip_deflection_analytic())
    for s in SITES:
        om, dets = annual_omega(s, md)
        D = om / (2e6 * np.array([d["FAT"] for d in dets]) ** 3)
        print(s, "max D/yr", D.max(), "argmax", dets[int(np.argmax(D))]["name"])
        for d, x in zip(dets, D):
            print(f"   {d['name']:16s} z={d['z']:5.1f} sec{d['sec']} D20={20 * x:.3f}")
