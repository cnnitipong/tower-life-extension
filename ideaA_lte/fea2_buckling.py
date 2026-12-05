"""Task 2: buckling of the full-height shell tower under the 50-yr storm (fea2_model.py geometry).

  python fea2_buckling.py lba M1 framed|unframed [thin]   # linear buckling (LBA)
  python fea2_buckling.py gmnia M1 framed|unframed [thin] [sign]   # GMNIA (EN 1993-1-6 sense)
  python fea2_buckling.py collect

Load case: gravity (self weight, rho = 8500 kg/m3, plus RNA weight 3.43 MN) held constant, then the
50-yr storm hub force F (base moment 0.40 f_y W_base = 138.5 MNm) scaled by the load factor lambda.
The storm pushes the tower towards the door, so the door is on the compression side.

LBA: (K + K_sigma(G) + lambda K_sigma(W)) phi = 0; K from OpenSees element matrices (ASDShellQ4 /
ASDShellT3 / beams), K_sigma = initial-stress matrix of the shells from the linear membrane forces
(fea2_model.geometric_stiffness); scipy eigsh in buckling mode. The proportional variant (gravity scaled
too) is also reported.

GMNIA: OpenSees, corotational ASDShellQ4/T3, LayeredShell with 5 layers of J2PlateFibre (E = 210 GPa,
nu = 0.3, f_y = 355 MPa, no hardening: elastic-perfectly plastic), corotational beams; eigenmode-affine
imperfection from the LBA mode of the same configuration with amplitude per EN 1993-1-6:2007 8.7.2
(fabrication quality class B):
    dw0_eq = max(l_g * U_n1, n_i * t * U_n2),  l_g = 4 sqrt(r t),  U_n1 = U_n2 = 0.016 (class B), n_i = 25
gravity applied first (load control), then displacement control of the tower-top master node along
-x (towards the door) through and beyond the peak.
"""
from __future__ import annotations

import json
import os
import sys
import time

import fea2_model as fm
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import tower
from fea2_shell_tower import assemble

OUTD = fm.OUTD
U_N1 = U_N2 = 0.016      # EN 1993-1-6:2007 Table 8.4, class B (recommended values)
N_I = 25.0


def tag(name, frame, thin):
    return f"{name}_{'framed' if frame else 'unframed'}" + ("" if thin == 1.0 else f"_thin{thin:g}")


def lba(name, frame=True, thin=1.0, k=6):
    t0 = time.time()
    m = fm.make_mesh(name)
    K, Md, free, full, t_ass = assemble(m, frame=frame, thin=thin)
    ndof = K.shape[0]
    UG, resG, _, _, _ = fm.static_ops(m, frame=frame, load="gravity", thin=thin)
    UW, resW, umW, _, _ = fm.static_ops(m, frame=frame, load="storm", thin=thin)
    NG = fm.membrane_forces_from_disp(m, UG[:, :3], thin)
    NW = fm.membrane_forces_from_disp(m, UW[:, :3], thin)
    KG = fm.kg_matrix(m, NG, ndof)
    KW = fm.kg_matrix(m, NW, ndof)
    ix = np.ix_(free, free)
    A = (K + KG)[free][:, free].tocsc()
    B = (-KW)[free][:, free].tocsc()
    t1 = time.time()
    lam, V = spla.eigsh(A, k=k, M=B, sigma=1.0, which="LA", mode="buckling")
    o = np.argsort(lam); lam = lam[o]; V = V[:, o]
    pos = lam > 0
    lam = lam[pos]; V = V[:, pos]
    t_eig = time.time() - t1
    # proportional variant (gravity scaled with the storm)
    A2 = K[free][:, free].tocsc()
    B2 = (-(KW + KG))[free][:, free].tocsc()
    lam2 = spla.eigsh(A2, k=3, M=B2, sigma=1.0, which="LA", mode="buckling", return_eigenvectors=False)
    lam2 = np.sort(lam2[lam2 > 0])
    n = len(m["xyz"])
    modes = []
    loc = []
    for j in range(V.shape[1]):
        phi = np.zeros(ndof); phi[free] = V[:, j]
        u = phi[: 6 * n].reshape(-1, 6)[:, :3]
        rad = np.c_[m["xyz"][:, 0], m["xyz"][:, 1]] / np.hypot(m["xyz"][:, 0], m["xyz"][:, 1])[:, None]
        ur = u[:, 0] * rad[:, 0] + u[:, 1] * rad[:, 1]
        i = int(np.argmax(np.abs(ur)))
        sc = 1.0 / ur[i] * (-1.0)            # normalise: -1 (inward) at the largest radial amplitude
        modes.append(u * sc)
        th = np.degrees(np.arctan2(m["xyz"][i, 1], m["xyz"][i, 0]))
        loc.append(dict(z=float(m["xyz"][i, 2]), theta_deg=float(th),
                        dist_from_door_deg=float(abs(fm.wrap(np.radians(th) - fm.TH_DOOR)) * 180 / np.pi)))
    np.save(os.path.join(OUTD, f"lba_modes_{tag(name, frame, thin)}.npy"), np.array(modes[:3]))
    # verification metric: peak compressive membrane stress at lambda_1 vs classical 0.605 E t / R
    ei = fm.elem_info(m)
    sig = (NG[:, 0] + lam[0] * NW[:, 0]) / (ei["t"] * thin)
    zc = ei["cen"][:, 2]
    far = np.abs(fm.door_distance(fm.wrap(np.arctan2(ei["cen"][:, 1], ei["cen"][:, 0]) - fm.TH_DOOR) * fm.R_mid(zc), zc)) > 1.5
    j = np.argmin(np.where(far, sig, 0))
    scl = 0.605 * fm.E * ei["t"][j] * thin / fm.R_mid(zc[j])
    out = dict(case=tag(name, frame, thin), lam=[float(v) for v in lam], lam_proportional=[float(v) for v in lam2],
               mode_peak=loc, n_shells=int(len(ei["conns"])), n_dof=int(ndof),
               sigma_cr_far_from_door_MPa=float(-sig[j] / 1e6), z_at=float(zc[j]), sigma_classical_MPa=float(scl / 1e6),
               ratio_to_classical=float(-sig[j] / scl), t_eig=t_eig, t_total=time.time() - t0)
    json.dump(out, open(os.path.join(OUTD, f"lba_{tag(name, frame, thin)}.json"), "w"), indent=1)
    print(json.dumps(out), flush=True)
    return out


def imperfection_amplitude(z, thin=1.0):
    t = float(fm.t_can(z)) * thin
    r = float(fm.R_mid(z))
    lg = 4 * np.sqrt(r * t)
    a1 = lg * U_N1
    a2 = N_I * t * U_N2
    return max(a1, a2), dict(t=t, r=r, l_g=lg, dw1=a1, dw2=a2)


def gmnia(name, frame=True, thin=1.0, sign=1.0, imperf=True, du0=0.05, u_max=6.0, max_steps=400, tagx=""):
    import openseespy.opensees as ops
    t0 = time.time()
    m = fm.make_mesh(name)
    key = tag(name, frame, thin)
    run_tag = key + ("" if imperf else "_perfect") + ("" if sign > 0 else "_neg") + tagx
    imp = None
    amp_info = None
    if imperf:
        lb = json.load(open(os.path.join(OUTD, f"lba_{key}.json")))
        mode = np.load(os.path.join(OUTD, f"lba_modes_{key}.npy"))[0]
        zc = lb["mode_peak"][0]["z"]
        amp, amp_info = imperfection_amplitude(zc, thin)
        imp = sign * amp * mode                  # mode normalised to -1 (inward) at its peak
        amp_info["amplitude"] = amp; amp_info["z_peak"] = zc
    info = fm.build_ops(m, nonlinear=True, frame=frame, thin=thin, imperf=imp, mass=False)
    master = info["master"]
    L = fm.storm_loads()
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    fm.apply_gravity(ops, info, m, thin)
    ops.system("UmfPack"); ops.numberer("RCM"); ops.constraints("Plain")
    ops.test("NormDispIncr", 1e-6, 30)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.25)
    ops.analysis("Static")
    ok = ops.analyze(4)
    if ok != 0:
        raise RuntimeError("gravity step failed")
    ops.loadConst("-time", 0.0)
    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    fm.apply_storm(ops, info, L["F"], L["M_top"])
    curve = [(0.0, float(ops.nodeDisp(master, 1)), 0)]
    du = du0
    peak = (0.0, 0.0)
    n = len(m["xyz"])
    snaps = {}
    step = 0
    status = "running"
    while step < max_steps:
        ops.integrator("DisplacementControl", master, 1, -du)
        ok = ops.analyze(1)
        if ok != 0:                                   # fallbacks: Krylov, line search, then a looser
            for alg, tol, nit in (("KrylovNewton", 1e-6, 60), ("NewtonLineSearch", 1e-6, 100),
                                  ("ModifiedNewton", 1e-5, 200)):
                ops.test("NormDispIncr", tol, nit)
                ops.algorithm(alg)
                ok = ops.analyze(1)
                if ok == 0:
                    break
            ops.test("NormDispIncr", 1e-6, 30)
            ops.algorithm("Newton")
        if ok != 0:
            du *= 0.5
            if du < 1e-4:
                status = "no convergence (step < 0.1 mm)"
                break
            continue
        step += 1
        lam = ops.getLoadFactor(2)
        ux = ops.nodeDisp(master, 1)
        curve.append((float(lam), float(ux), int(ops.testIter())))
        if lam > peak[0]:
            peak = (lam, ux)
            snaps["peak"] = np.array([ops.nodeDisp(i + 1)[:3] for i in range(n)])
        print(f"{run_tag} step {step} lam {lam:.4f} ux {ux:.3f} du {du:.4f} it {ops.testIter()} t {time.time() - t0:.0f}", flush=True)
        if ops.testIter() < 6 and du < 0.1:
            du = min(du * 1.5, 0.1)
        if lam < 0.80 * peak[0]:
            status = "post-peak to 80 % of peak"
            break
        if abs(ux) > u_max:
            status = "displacement limit"
            break
    snaps["end"] = np.array([ops.nodeDisp(i + 1)[:3] for i in range(n)])
    ops.wipe()
    passed = bool(len(curve) > 2 and curve[-1][0] < 0.995 * peak[0])
    out = dict(case=run_tag, lam_peak=float(peak[0]), ux_peak=float(peak[1]), status=status, steps=step,
               peak_passed=passed, lam_last=float(curve[-1][0]),
               curve=curve, imperfection=amp_info, t_total=time.time() - t0, n_shells=int(info["n_shell"]))
    json.dump(out, open(os.path.join(OUTD, f"gmnia_{run_tag}.json"), "w"), indent=1)
    np.savez(os.path.join(OUTD, f"gmnia_{run_tag}_snaps.npz"), imp=(imp if imp is not None else np.zeros((n, 3))), **snaps)
    print(json.dumps({k: v for k, v in out.items() if k != "curve"}), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "lba":
        lba(a[2], a[3] == "framed", float(a[4]) if len(a) > 4 else 1.0)
    elif a[1] == "gmnia":
        gmnia(a[2], a[3] == "framed", float(a[4]) if len(a) > 4 else 1.0, float(a[5]) if len(a) > 5 else 1.0)
    elif a[1] == "gmna":
        gmnia(a[2], a[3] == "framed", 1.0, imperf=False)
