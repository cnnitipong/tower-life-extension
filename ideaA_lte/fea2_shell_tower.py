"""Task 1: full-height (87.6 m) shell model of the NREL 5-MW tower with a framed door.

  python fea2_shell_tower.py run M1     # coarse mesh  (~32k shells)
  python fea2_shell_tower.py run M2     # fine mesh    (~54k shells)
  python fea2_shell_tower.py collect    # mesh check + summary block -> results/ideaA/fea2/shell_summary.json

Per mesh: (a) modal analysis (K from OpenSees element matrices, lumped mass, scipy shift-invert),
fore-aft modes vs the beam model of tower.py; (b) linear static analysis under the 50-yr storm top load
(base moment 0.40 f_y W_base) for the framed and unframed door: vertical stress field, membrane stress
along two meridians vs beam theory, IIW type-a hot-spot SCFs (0.4t / 1.0t linear extrapolation) at the
base, the girth weld z = 13.14 m, the two section flanges and around the door edge.
Model definition: fea2_model.py.
"""
from __future__ import annotations

import json
import os
import sys
import time

import fea2_model as fm  # sets single-thread BLAS env before numpy
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import LinearNDInterpolator

import tower

OUTD = fm.OUTD


def assemble(m, frame=True, thin=1.0):
    t0 = time.time()
    K, fixed, full = fm.element_stiffness_ops(m, frame=frame, thin=thin)
    ndof = K.shape[0]
    Md = np.zeros(ndof)
    mn = fm.lumped_mass_nodes(m, thin)
    for d in range(3):
        Md[6 * np.arange(len(mn)) + d] = mn
    ms = full["master"] - 1
    Md[6 * ms + np.arange(3)] += tower.M_RNA
    free = np.setdiff1d(np.arange(ndof), fixed)
    return K, Md, free, full, time.time() - t0


def modal(K, Md, free, master, nmodes=14):
    Kff = K[free][:, free].tocsc()
    Mff = sp.diags(Md[free]).tocsc()
    lam, V = spla.eigsh(Kff, k=nmodes, M=Mff, sigma=-1.0, which="LM")
    o = np.argsort(lam); lam = lam[o]; V = V[:, o]
    f = np.sqrt(np.maximum(lam, 0)) / 2 / np.pi
    ndof = K.shape[0]
    rx = np.zeros(ndof); rx[0::6] = 1
    ry = np.zeros(ndof); ry[1::6] = 1
    Mt = Md.sum() / 3
    modes = []
    for j in range(nmodes):
        phi = np.zeros(ndof); phi[free] = V[:, j]
        mm = phi @ (Md * phi)
        gx = phi @ (Md * rx) / np.sqrt(mm); gy = phi @ (Md * ry) / np.sqrt(mm)
        modes.append(dict(f=float(f[j]), meff_x=float(gx ** 2 / Mt), meff_y=float(gy ** 2 / Mt),
                          top_ux=float(phi[6 * (master - 1)]), top_uy=float(phi[6 * (master - 1) + 1])))
    return f, V, modes


# ---------------------------------------------------------------- stress post-processing
def elem_fields(m, res):
    ei = fm.elem_info(m)
    S = fm.surface_stress(res, ei["t"])
    c = ei["cen"]
    th = np.arctan2(c[:, 1], c[:, 0])
    return ei, S, th, c[:, 2]


def membrane_profile(m, res, F, theta0, half_width=0.12, dz=1.0):
    ei, S, th, z = elem_fields(m, res)
    R = fm.R_mid(z)
    sel = np.abs(fm.wrap(th - theta0)) * R < half_width
    sig_m = res[:, 0] / ei["t"]
    zb = np.arange(0, fm.H + dz, dz)
    out = []
    for a, b in zip(zb[:-1], zb[1:]):
        s = sel & (z >= a) & (z < b)
        if s.sum() == 0:
            continue
        zc = z[s].mean()
        nom = fm.nominal_stress(zc, theta0, F)
        out.append((float(zc), float(sig_m[s].mean()), float(nom)))
    return np.array(out)


def hotspot_line(m, res, F, z_line, theta0, sides=(1, -1)):
    """Hot-spot SCF at a circumferential weld line (z_line) at angle theta0: vertical surface stress
    (both faces) interpolated at 0.4 t and 1.0 t from the line, linear extrapolation to the line,
    over the beam nominal stress at the weld. Returns per side and face."""
    ei, S, th, z = elem_fields(m, res)
    R0 = fm.R_mid(z_line)
    s = fm.wrap(th - theta0) * fm.R_mid(z)
    near = (np.abs(s) < 0.6) & (np.abs(z - z_line) < 0.6)
    out = {}
    for side in sides:
        zz = z_line + side * 1e-6
        if zz < 0:
            continue
        t = float(fm.t_can(zz))
        selp = near & (np.sign(z - z_line) == side)
        pts = np.c_[s[selp], z[selp]]
        nom = fm.nominal_stress(zz, theta0, F)
        r = {}
        for face, k in (("outer", 0), ("inner", 1)):
            ip = LinearNDInterpolator(pts, S["s11"][selp, k])
            v04 = float(ip(0.0, z_line + side * 0.4 * t)); v10 = float(ip(0.0, z_line + side * 1.0 * t))
            hs = 1.67 * v04 - 0.67 * v10
            r[face] = dict(s04=v04 / nom, s10=v10 / nom, scf_hs=hs / nom)
        # membrane-only ratio at 1.0 t
        ipm = LinearNDInterpolator(pts, res[selp, 0] / ei["t"][selp])
        r["membrane_1t"] = float(ipm(0.0, z_line + side * 1.0 * t)) / nom
        r["scf_hs"] = max(abs(r["outer"]["scf_hs"]), abs(r["inner"]["scf_hs"]))
        r["t"] = t; r["nominal_MPa"] = nom / 1e6
        out["above" if side > 0 else "below"] = r
    out["scf_hs"] = max(v["scf_hs"] for v in out.values() if isinstance(v, dict))
    return out


def door_perimeter(n=240):
    """Points on the opening boundary (s, z) with outward normal and tangent, and perimeter angle."""
    hw, z0, z1, r = fm.W_DOOR / 2, fm.Z_DOOR[0], fm.Z_DOOR[1], fm.R_CORNER
    cz = 0.5 * (z0 + z1)
    # parametrise by arc length along the rounded rectangle
    pts = []
    L1 = 2 * (hw - r); L2 = 2 * ((z1 - z0) / 2 - r); Lc = 0.5 * np.pi * r
    per = 2 * L1 + 2 * L2 + 4 * Lc
    for u in np.linspace(0, per, n, endpoint=False):
        # start at the bottom middle, counter-clockwise (s increasing first)
        segs = [("line", (0, z0), (1, 0), hw - r), ("arc", (hw - r, z0 + r), -np.pi / 2, Lc),
                ("line", (hw, z0 + r), (0, 1), L2), ("arc", (hw - r, z1 - r), 0.0, Lc),
                ("line", (hw - r, z1), (-1, 0), L1), ("arc", (-hw + r, z1 - r), np.pi / 2, Lc),
                ("line", (-hw, z1 - r), (0, -1), L2), ("arc", (-hw + r, z0 + r), np.pi, Lc),
                ("line", (-hw + r, z0), (1, 0), hw - r)]
        a = u
        for kind, p0, d, Ls in segs:
            if a <= Ls + 1e-12:
                if kind == "line":
                    p = np.array(p0) + a * np.array(d); tng = np.array(d, float)
                else:
                    ang = d + a / r
                    p = np.array(p0) + r * np.array([np.cos(ang), np.sin(ang)])
                    tng = np.array([-np.sin(ang), np.cos(ang)])
                nrm = np.array([tng[1], -tng[0]])        # outward (opening is on the left of travel)
                pts.append((p[0], p[1], nrm[0], nrm[1], tng[0], tng[1], np.degrees(np.arctan2(p[1] - cz, p[0]))))
                break
            a -= Ls
    return np.array(pts)


def hotspot_door(m, res, F, t_door=None):
    ei, S, th, z = elem_fields(m, res)
    s = fm.wrap(th - fm.TH_DOOR) * fm.R_mid(z)
    sel = (np.abs(s) < 1.6) & (z < 5.0)
    pts = np.c_[s[sel], z[sel]]
    t_door = t_door or float(fm.t_can(2.2))
    ip = {}
    for k in ("s11", "s22", "s12"):
        for face in (0, 1):
            ip[(k, face)] = LinearNDInterpolator(pts, S[k][sel, face])
    P = door_perimeter()
    rows = []
    for (ps, pz, nx, nz_, tx, tz, ang) in P:
        vals = {}
        for d in (0.4, 1.0):
            q = (ps + nx * d * t_door, pz + nz_ * d * t_door)
            for face in (0, 1):
                s11 = float(ip[("s11", face)](*q)); s22 = float(ip[("s22", face)](*q)); s12 = float(ip[("s12", face)](*q))
                # tangent in (e1 = vertical, e2 = -hoop) components
                t1, t2 = tz, -tx
                stt = s11 * t1 * t1 + 2 * s12 * t1 * t2 + s22 * t2 * t2
                vals[(d, face, "tt")] = stt; vals[(d, face, "zz")] = s11
        thp = fm.TH_DOOR + ps / fm.R_mid(pz)
        nom = abs(fm.nominal_stress(pz, thp, F))
        r = dict(s=ps, z=pz, ang=ang, nom=nom)
        for comp in ("tt", "zz"):
            hs = [1.67 * vals[(0.4, f, comp)] - 0.67 * vals[(1.0, f, comp)] for f in (0, 1)]
            r["hs_" + comp] = max(abs(h) for h in hs) / nom
        rows.append(r)
    hs_tt = np.array([r["hs_tt"] for r in rows]); hs_zz = np.array([r["hs_zz"] for r in rows])
    k = int(np.nanargmax(hs_tt)); kz = int(np.nanargmax(hs_zz))
    # mid-height of the vertical sides (the location of the 'door edge' detail in tower.py)
    mid = [r for r in rows if abs(r["z"] - 2.2) < 0.06 and abs(abs(r["s"]) - fm.W_DOOR / 2) < 1e-6]
    return dict(max_tt=float(hs_tt[k]), at_tt=dict(s=rows[k]["s"], z=rows[k]["z"], ang=rows[k]["ang"]),
                max_zz=float(hs_zz[kz]), at_zz=dict(s=rows[kz]["s"], z=rows[kz]["z"], ang=rows[kz]["ang"]),
                side_mid_tt=float(np.mean([r["hs_tt"] for r in mid])) if mid else None,
                profile=[(r["ang"], r["s"], r["z"], r["hs_tt"], r["hs_zz"]) for r in rows])


# ---------------------------------------------------------------- driver
def run(name):
    t_all = time.time()
    m = fm.make_mesh(name)
    L = fm.storm_loads()
    F = L["F"]
    out = dict(mesh=name, n_nodes=int(len(m["xyz"])), n_quads=int(len(m["quads"])), n_tris=int(len(m["tris"])),
               n_door_frame_beams=int(len(m["door_seg"])), loads=L, t_mesh=float(m["t_mesh"]))
    # ---- stiffness, modal
    K, Md, free, full, t_ass = assemble(m, frame=True)
    out["n_dof"] = int(K.shape[0]); out["t_assembly"] = t_ass
    print(name, "assembled", K.shape, round(t_ass, 1), flush=True)
    t0 = time.time()
    f, V, modes = modal(K, Md, free, full["master"])
    out["t_modal"] = time.time() - t0
    print(name, "modal", round(out["t_modal"], 1), [round(md["f"], 3) for md in modes], flush=True)
    out["modes"] = modes
    fa = [md for md in modes if md["meff_x"] > max(md["meff_y"], 1e-3)]
    out["f_fore_aft"] = [fa[0]["f"], fa[1]["f"]] if len(fa) > 1 else [fa[0]["f"]]
    beam = tower.modal()
    out["f_beam"] = [float(v) for v in beam["omega"][:2] / 2 / np.pi]
    out["tower_mass_t"] = float(Md[0::6][:len(m["xyz"])].sum() / 1e3)
    # save mode shapes of the first two fore-aft modes (mesh nodes, translations)
    keep = []
    for j, md in enumerate(modes):
        if md in fa[:2]:
            phi = np.zeros(K.shape[0]); phi[free] = V[:, j]
            keep.append(phi[: 6 * len(m["xyz"])].reshape(-1, 6)[:, :3])
    np.save(os.path.join(OUTD, f"modes_{name}.npy"), np.array(keep))
    # ---- static, framed and unframed
    for frame in (True, False):
        key = "framed" if frame else "unframed"
        U, res, um, info, t_st = fm.static_ops(m, frame=frame, load="storm")
        r = dict(t_static=t_st, top_disp_x=float(um[0]))
        if frame:
            # verification: residual of the scipy-assembled K with the OpenSees displacements
            ndof = K.shape[0]
            u = np.zeros(ndof)
            u[: 6 * len(m["xyz"])] = U.ravel()
            # master + ring nodes are not returned by static_ops: re-solve with scipy for a full check
            fvec = np.zeros(ndof); ms = full["master"] - 1
            fvec[6 * ms] = -F; fvec[6 * ms + 4] = -L["M_top"]
            Kff = K[free][:, free].tocsc()
            t0 = time.time()
            try:                                   # pypardiso (PC) uses far less memory than SuperLU
                import pypardiso
                us = pypardiso.spsolve(Kff.tocsr(), fvec[free])
            except ImportError:
                us = spla.spsolve(Kff, fvec[free], permc_spec="MMD_AT_PLUS_A")
            uf = np.zeros(ndof); uf[free] = us
            Us = uf[: 6 * len(m["xyz"])].reshape(-1, 6)
            r["verify_scipy_vs_ops_maxdiff_rel"] = float(np.abs(Us - U)[:, :3].max() / np.abs(U[:, :3]).max())
            r["t_scipy_static"] = time.time() - t0
            # beam check of the top deflection: unit-load method incl. top couple
            zz = np.linspace(0, fm.H, 4000)
            _, I, _ = tower.section(zz)
            Mz = F * (tower.H_HUB - zz)
            r["top_disp_beam"] = float(-np.trapezoid(Mz * (fm.H - zz) / (fm.E * I), zz))
            # membrane force check: displacement-based vs OpenSees
            Nd = fm.membrane_forces_from_disp(m, U[:, :3])
            sel = np.abs(res[:, 0]) > 0.2 * np.abs(res[:, 0]).max()
            r["check_N11_disp_vs_ops_median_ratio"] = float(np.median(Nd[sel, 0] / res[sel, 0]))
        r["membrane_tension_side"] = membrane_profile(m, res, F, 0.0).tolist()
        r["membrane_door_side"] = membrane_profile(m, res, F, np.pi).tolist()
        prof = np.array(r["membrane_tension_side"])
        a = (prof[:, 0] > 8) & (prof[:, 0] < 80) & (np.abs(prof[:, 0] - 29.2) > 1.5) & (np.abs(prof[:, 0] - 58.4) > 1.5)
        r["membrane_over_beam_tension_side_8_80m"] = [float(np.min(prof[a, 1] / prof[a, 2])), float(np.max(prof[a, 1] / prof[a, 2]))]
        prof = np.array(r["membrane_door_side"])
        a = (prof[:, 0] > 8) & (prof[:, 0] < 80) & (np.abs(prof[:, 0] - 29.2) > 1.5) & (np.abs(prof[:, 0] - 58.4) > 1.5)
        r["membrane_over_beam_door_side_8_80m"] = [float(np.min(prof[a, 1] / prof[a, 2])), float(np.max(prof[a, 1] / prof[a, 2]))]
        hs = {}
        hs["base_tension_side"] = hotspot_line(m, res, F, 0.0, 0.0, sides=(1,))
        hs["base_below_door"] = hotspot_line(m, res, F, 0.0, np.pi, sides=(1,))
        hs["girth_z13.14"] = hotspot_line(m, res, F, fm.Z_HS_GIRTH, 0.0)
        hs["flange_z29.2"] = hotspot_line(m, res, F, 29.2, 0.0)
        hs["flange_z58.4"] = hotspot_line(m, res, F, 58.4, 0.0)
        hs["door"] = hotspot_door(m, res, F)
        r["hotspot"] = hs
        out[key] = r
        np.savez(os.path.join(OUTD, f"static_{name}_{key}.npz"), U=U, res=res)
        print(name, key, "top", um[0], {k: round(v["scf_hs"], 3) for k, v in hs.items() if k != "door"},
              "door tt", round(hs["door"]["max_tt"], 3), "zz", round(hs["door"]["max_zz"], 3), flush=True)
    out["t_total"] = time.time() - t_all
    json.dump(out, open(os.path.join(OUTD, f"shell_{name}.json"), "w"), indent=1)
    print(name, "f_fa", out["f_fore_aft"], "beam", out["f_beam"], "t", out["t_total"], flush=True)


ASSUMED = {"base": 1.15, "door": 1.60, "girth": 1.10, "flange": 1.20}


def collect():
    R = {n: json.load(open(os.path.join(OUTD, f"shell_{n}.json"))) for n in ("M1", "M2")}
    rel = lambda a, b: float((a - b) / b)
    s = {}
    for n, r in R.items():
        d = dict(n_shells=r["n_quads"] + r["n_tris"], n_quads=r["n_quads"], n_tris=r["n_tris"], n_dof=r["n_dof"],
                 f_fore_aft_Hz=r["f_fore_aft"], f_beam_Hz=r["f_beam"], t_total_s=r["t_total"])
        for key in ("framed", "unframed"):
            h = r[key]["hotspot"]
            d[key] = dict(
                scf_base=max(h["base_tension_side"]["scf_hs"], h["base_below_door"]["scf_hs"]),
                scf_base_tension_side=h["base_tension_side"]["scf_hs"], scf_base_below_door=h["base_below_door"]["scf_hs"],
                scf_girth=h["girth_z13.14"]["scf_hs"], scf_flange_29=h["flange_z29.2"]["scf_hs"],
                scf_flange_58=h["flange_z58.4"]["scf_hs"], scf_door_tangential_max=h["door"]["max_tt"],
                scf_door_tangential_at=h["door"]["at_tt"], scf_door_vertical_max=h["door"]["max_zz"],
                scf_door_side_mid=h["door"]["side_mid_tt"], top_disp_m=r[key]["top_disp_x"],
                membrane_over_beam_tension_side=r[key]["membrane_over_beam_tension_side_8_80m"],
                membrane_over_beam_door_side=r[key]["membrane_over_beam_door_side_8_80m"])
        d["verify"] = dict(scipy_vs_ops=r["framed"]["verify_scipy_vs_ops_maxdiff_rel"],
                           top_disp_shell=r["framed"]["top_disp_x"], top_disp_beam=r["framed"]["top_disp_beam"],
                           N11_disp_vs_ops=r["framed"]["check_N11_disp_vs_ops_median_ratio"])
        s[n] = d
    a, b = s["M1"], s["M2"]
    s["mesh_check_M1_vs_M2"] = dict(
        f1=rel(a["f_fore_aft_Hz"][0], b["f_fore_aft_Hz"][0]), f2=rel(a["f_fore_aft_Hz"][1], b["f_fore_aft_Hz"][1]),
        **{k: rel(a["framed"][k], b["framed"][k]) for k in ("scf_base", "scf_girth", "scf_flange_29", "scf_flange_58",
                                                            "scf_door_tangential_max", "scf_door_vertical_max")},
        scf_door_unframed=rel(a["unframed"]["scf_door_tangential_max"], b["unframed"]["scf_door_tangential_max"]))
    s["assumed_scf"] = ASSUMED
    json.dump(s, open(os.path.join(OUTD, "shell_summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        collect()
