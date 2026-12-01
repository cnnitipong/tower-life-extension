"""3D shell finite element model of the lower tower with the door opening (OpenSees, ASDShellQ4).

Purpose: compute the stress concentration factor (SCF) at the door edges, which the beam
model of tower.py assumes as 1.6, and produce stress fields for contour plots.

Model
  * lower tower from the base to z = Z_TOP (default 14 m), tapered as tower.geometry,
    shell thickness varying with height, E = 210 GPa, nu = 0.3;
  * door opening centred at z = 2.2 m (bottom 0.6 m, top 3.8 m), width W_DOOR, rounded corners;
  * optional door frame: flat bar (depth D_FR radial x thickness T_FR) as elastic beams along the
    opening edge;
  * base fixed; at the top a pure bending moment M is applied as consistent vertical nodal forces
    (linear stress distribution), plus a shear force F = M / (H_HUB - Z_TOP) at the top ring
    so that the moment gradient near the door matches the tower (moment ratio exact at the door);
  * the bending axis is chosen so that the door centre lies on the extreme compression or
    tension fibre (the governing direction for the door edges is then near the extreme fibre).
SCF = peak vertical membrane-plus-bending stress next to the door edge (outer or inner surface)
divided by the nominal beam stress M(z) * y / I(z) at the same point of the closed section.

  python shell_door.py check     beam-theory check without door
  python shell_door.py scf       SCF for unframed and framed doors and two meshes
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import tower

OUTD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ideaA", "shell")
os.makedirs(OUTD, exist_ok=True)

E, NU = 210e9, 0.3
Z_TOP = 14.0
Z_DOOR = (0.6, 3.8)
W_DOOR = 1.2           # m, clear width of the opening (door edges at +-11.5 deg in tower.py)
R_CORNER = 0.3         # m, corner radius
D_FR, T_FR = 0.25, 0.05  # m, flat-bar frame: radial depth x thickness
THETA_DOOR = np.deg2rad(200.0)
SOLVER = "SparseGEN"


def mesh(n_circ=128, dz_fine=0.08, dz_coarse=0.35, ds_edge=None):
    """Grid in z and theta. With ds_edge, the hoop spacing is graded down to ds_edge [m] at the
    two vertical door edges (geometric growth 1.15 away from them), and dz_fine applies near the door."""
    zf = np.arange(0.0, 5.0 + 1e-9, dz_fine)
    zc = np.arange(5.0 + dz_coarse, Z_TOP + 1e-9, dz_coarse)
    z = np.r_[zf, zc]
    if ds_edge is not None:
        # grade z towards the top and bottom of the opening (corner zones)
        extra = []
        for z0 in Z_DOOR:
            o = [0.0]; d = ds_edge
            while o[-1] < R_CORNER + 0.15:
                o.append(o[-1] + d); d = min(d * 1.15, dz_fine)
            o = np.array(o)
            extra += list(z0 + o) + list(z0 - o)
        z = np.unique(np.round(np.r_[z, [e for e in extra if 0 < e < 5.0]], 6))
        keep = [z[0]]
        for v in z[1:]:
            if v - keep[-1] > 0.3 * ds_edge or v in Z_DOOR:
                if v - keep[-1] <= 0.3 * ds_edge:
                    keep[-1] = v
                else:
                    keep.append(v)
        z = np.array(keep)
    if ds_edge is None:
        th = np.linspace(0, 2 * np.pi, n_circ, endpoint=False)
        return z, th
    R0 = 2.9
    hw = W_DOOR / 2
    base = 2 * np.pi * R0 / n_circ
    # graded offsets from an edge, both sides
    off = [0.0]
    d = ds_edge
    while off[-1] < 0.8:
        off.append(off[-1] + d); d = min(d * 1.15, base)
    off = np.array(off)
    s_pts = np.r_[hw - off[::-1], hw + off[1:], -hw - off[::-1], -hw + off[1:]]
    s_pts = s_pts[np.abs(s_pts) <= hw + 0.8]
    s_pts = np.unique(np.round(s_pts, 6))
    th_loc = THETA_DOOR + s_pts / R0
    span = (s_pts.max() - s_pts.min()) / R0
    n_rest = max(8, int(round((2 * np.pi - span) * R0 / base)))
    th_rest = np.linspace(th_loc.max(), th_loc.min() + 2 * np.pi, n_rest + 2)[1:-1]
    th = np.sort(np.r_[th_loc, th_rest] % (2 * np.pi))
    return z, th


def _mid(th, j):
    a, b = th[j], th[(j + 1) % len(th)]
    return (a + ((b - a) % (2 * np.pi)) / 2) % (2 * np.pi)


def in_door(s, z):
    """Rounded-rectangle opening in (arc length s from door centre, z)."""
    hw, z0, z1, r = W_DOOR / 2, Z_DOOR[0], Z_DOOR[1], R_CORNER
    if abs(s) > hw or z < z0 or z > z1:
        return False
    dx = max(abs(s) - (hw - r), 0.0)
    dz = max(z0 + r - z, z - (z1 - r), 0.0)
    return dx * dx + dz * dz <= r * r


def build(door=True, frame=True, n_circ=128, dz_fine=0.08, M=50e6, ds_edge=None):
    import openseespy.opensees as ops
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    z, th = mesh(n_circ, dz_fine, ds_edge=ds_edge)
    nz, nt = len(z), len(th)
    D, t = tower.geometry(z)
    R = (D - t) / 2                                       # mid-surface radius
    nid = lambda i, j: i * nt + (j % nt) + 1
    for i in range(nz):
        for j in range(nt):
            ops.node(nid(i, j), float(R[i] * np.cos(th[j])), float(R[i] * np.sin(th[j])), float(z[i]))
    for j in range(nt):
        ops.fix(nid(0, j), 1, 1, 1, 1, 1, 1)
    # sections per element row
    elems = {}
    tag = 1
    removed = set()
    for i in range(nz - 1):
        tm = 0.5 * (t[i] + t[i + 1])
        ops.section("ElasticMembranePlateSection", i + 1, E, NU, float(tm), 0.0)
        for j in range(nt):
            thc = _mid(th, j)
            dth = (thc - THETA_DOOR + np.pi) % (2 * np.pi) - np.pi
            s = dth * 0.5 * (R[i] + R[i + 1])
            zc = 0.5 * (z[i] + z[i + 1])
            if door and in_door(s, zc):
                removed.add((i, j))
                continue
            ops.element("ASDShellQ4", tag, nid(i, j), nid(i, j + 1), nid(i + 1, j + 1), nid(i + 1, j), i + 1)
            elems[tag] = (i, j)
            tag += 1
    # frame beams along the opening boundary
    if door and frame:
        A = D_FR * T_FR
        Iy = T_FR * D_FR ** 3 / 12; Iz = D_FR * T_FR ** 3 / 12
        J = D_FR * T_FR ** 3 / 3
        G = E / (2 * (1 + NU))
        edges = set()
        for (i, j) in removed:
            for (a, b), nb in (((nid(i, j), nid(i, j + 1)), (i - 1, j)), ((nid(i + 1, j), nid(i + 1, j + 1)), (i + 1, j)),
                               ((nid(i, j), nid(i + 1, j)), (i, j - 1)), ((nid(i, j + 1), nid(i + 1, j + 1)), (i, (j + 1) % nt))):
                if nb not in removed and 0 <= nb[0] < nz - 1:
                    edges.add(tuple(sorted((a, b))))
        tt = 1000
        for k, (a, b) in enumerate(sorted(edges)):
            xa = np.array(ops.nodeCoord(a)); xb = np.array(ops.nodeCoord(b))
            mid = 0.5 * (xa + xb)
            radial = np.array([mid[0], mid[1], 0.0]); radial /= np.linalg.norm(radial)
            axis = (xb - xa) / np.linalg.norm(xb - xa)
            vecxz = radial - axis * (radial @ axis)
            ops.geomTransf("Linear", tt + k, *[float(v) for v in vecxz])
            ops.element("elasticBeamColumn", 100000 + k, a, b, A, E, G, J, Iy, Iz, tt + k)
    # nodes inside the opening that belong to no element are fixed (they carry nothing)
    used = set()
    for e in elems:
        used.update(ops.eleNodes(e))
    for k in range(1, nz * nt + 1):
        if k not in used:
            if k > nt:
                ops.fix(k, 1, 1, 1, 1, 1, 1)
    # loads at the top ring: bending moment about the axis perpendicular to the door direction
    i = nz - 1
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    Rt, ttop = R[i], t[i]
    I_top = np.pi * Rt ** 3 * ttop
    F_shear = M / (tower.H_HUB - Z_TOP)
    ex = np.array([np.cos(THETA_DOOR), np.sin(THETA_DOOR)])     # door direction (extreme fibre)
    for j in range(nt):
        y = Rt * (np.cos(th[j]) * ex[0] + np.sin(th[j]) * ex[1])
        sig = M * y / I_top                                       # + tension at the door side
        dsj = Rt * 0.5 * (((th[(j + 1) % nt] - th[j]) % (2 * np.pi)) + ((th[j] - th[j - 1]) % (2 * np.pi)))
        fz = sig * ttop * dsj
        fsh = F_shear * dsj / (2 * np.pi * Rt)                                        # shear towards the door side
        ops.load(nid(i, j), float(-fsh * ex[0]), float(-fsh * ex[1]), float(fz), 0.0, 0.0, 0.0)
    ops.system(SOLVER); ops.numberer("RCM"); ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError("analysis failed")
    # element stresses: vertical direction is local 2 for this node ordering (1->2 hoop, 1->4 vertical)
    out = []
    for e, (i_, j_) in elems.items():
        r = np.array(ops.eleResponse(e, "stresses")).reshape(-1, 8)  # per Gauss point: N11 N22 N12 M11 M22 M12 Q13 Q23
        tm = 0.5 * (t[i_] + t[i_ + 1])
        N22 = r[:, 1].mean(); M22 = r[:, 4].mean(); N11 = r[:, 0].mean(); N12 = r[:, 2].mean()
        s_out = N22 / tm + 6 * M22 / tm ** 2
        s_in = N22 / tm - 6 * M22 / tm ** 2
        thc = _mid(th, j_)
        zc = 0.5 * (z[i_] + z[i_ + 1])
        Rc = 0.5 * (R[i_] + R[i_ + 1])
        Dc, tc = tower.geometry(zc)
        Ic = np.pi / 8 * (Dc - tc) ** 3 * tc
        Mz = M + F_shear * (Z_TOP - zc)
        y = Rc * (np.cos(thc) * ex[0] + np.sin(thc) * ex[1])
        s_nom = Mz * y / Ic
        s_vm = np.sqrt((N11 / tm) ** 2 + (N22 / tm) ** 2 - (N11 / tm) * (N22 / tm) + 3 * (N12 / tm) ** 2)
        out.append((thc, zc, Rc, N22 / tm, s_out, s_in, s_nom, s_vm))
    return np.array(out), dict(nz=nz, nt=nt, n_el=len(elems), removed=len(removed))


def check():
    res, info = build(door=False)
    sel = (res[:, 1] > 3) & (res[:, 1] < 10)
    ratio = res[sel, 3] / np.where(np.abs(res[sel, 6]) > 1e3, res[sel, 6], np.nan)
    print(info, "membrane/nominal away from base and top: median", np.nanmedian(ratio), "IQR",
          np.nanpercentile(ratio, [25, 75]))
    return float(np.nanmedian(ratio))


def scf_of(res):
    """Peak |stress| / nominal next to the door edges (side zones), excluding the corners."""
    dth = (res[:, 0] - THETA_DOOR + np.pi) % (2 * np.pi) - np.pi
    s = dth * res[:, 2]
    hw = W_DOOR / 2
    side = (np.abs(s) > hw) & (np.abs(s) < hw + 0.25) & (res[:, 1] > Z_DOOR[0] + R_CORNER) & (res[:, 1] < Z_DOOR[1] - R_CORNER)
    near = (np.abs(s) < hw + 0.4) & (res[:, 1] > Z_DOOR[0] - 0.4) & (res[:, 1] < Z_DOOR[1] + 0.4)
    peak_side = np.max(np.maximum(np.abs(res[side, 4]), np.abs(res[side, 5])) / np.abs(res[side, 6]))
    peak_near = np.max(np.maximum(np.abs(res[near, 4]), np.abs(res[near, 5])) / np.abs(res[near, 6]))
    memb_side = np.max(np.abs(res[side, 3]) / np.abs(res[side, 6]))
    return dict(scf_side=float(peak_side), scf_side_membrane=float(memb_side), scf_near_incl_corners=float(peak_near))


def hotspot(res, t_door=0.0348):
    """IIW type-a hot-spot style value at the door side: vertical surface stress at mid-height of the
    door, read at 0.4 t and 1.0 t from the edge and extrapolated linearly to the edge."""
    dth = (res[:, 0] - THETA_DOOR + np.pi) % (2 * np.pi) - np.pi
    s = np.abs(dth * res[:, 2]) - W_DOOR / 2
    zmid = 0.5 * sum(Z_DOOR)
    vals = {}
    for side in (1, -1):
        sel = (np.sign(dth) == side) & (s > 0) & (s < 0.3) & (np.abs(res[:, 1] - zmid) < 0.6)
        ss = s[sel]; zz = res[sel, 1]
        ratio = np.maximum(np.abs(res[sel, 4]), np.abs(res[sel, 5])) / np.abs(res[sel, 6])
        # stress profile along s at the row closest to mid-height
        zr = zz[np.argmin(np.abs(zz - zmid))]
        row = np.abs(zz - zr) < 1e-9
        o = np.argsort(ss[row]); sp, rp = ss[row][o], ratio[row][o]
        r04 = np.interp(0.4 * t_door, sp, rp); r10 = np.interp(1.0 * t_door, sp, rp)
        vals[side] = dict(hs=float(1.67 * r04 - 0.67 * r10), first=float(rp[0]), s_first=float(sp[0]))
    return vals


def boundary_distance(s, z):
    """Signed distance from (s, z) to the rounded-rectangle opening (positive outside)."""
    hw, z0, z1, r = W_DOOR / 2, Z_DOOR[0], Z_DOOR[1], R_CORNER
    cz = 0.5 * (z0 + z1); hh = 0.5 * (z1 - z0)
    qx = np.abs(s) - (hw - r); qz = np.abs(z - cz) - (hh - r)
    out = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0)
    return out - r


def hotspot_all(res, t_door=0.0348):
    """Hot-spot style SCF around the whole opening: surface stress (largest principal-like value of
    the vertical stress on either face, over nominal) on the bands at 0.4 t and 1.0 t from the edge,
    binned by position along the edge (perimeter angle), extrapolated to the edge."""
    dth = (res[:, 0] - THETA_DOOR + np.pi) % (2 * np.pi) - np.pi
    s = dth * res[:, 2]
    z = res[:, 1]
    d = boundary_distance(s, z)
    ratio = np.maximum(np.abs(res[:, 4]), np.abs(res[:, 5])) / np.maximum(np.abs(res[:, 6]), 1.0)
    cz = 0.5 * sum(Z_DOOR)
    ang = np.arctan2(z - cz, s)
    bins = np.linspace(-np.pi, np.pi, 73)
    hs = []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (ang >= a) & (ang < b)
        b4 = sel & (np.abs(d - 0.4 * t_door) < 0.25 * t_door)
        b10 = sel & (np.abs(d - 1.0 * t_door) < 0.25 * t_door)
        if b4.any() and b10.any():
            hs.append((0.5 * (a + b), 1.67 * ratio[b4].mean() - 0.67 * ratio[b10].mean()))
    hs = np.array(hs)
    k = int(np.argmax(hs[:, 1]))
    return dict(max=float(hs[k, 1]), angle_deg=float(np.rad2deg(hs[k, 0])), profile=hs.tolist())


def run_scf():
    out = {"check_membrane_over_nominal": check()}
    runs = []
    for fr in (False, True):
        for ds, dz in ((0.02, 0.05), (0.01, 0.035), (0.006, 0.025)):
            runs.append((f"{'framed' if fr else 'unframed'}_ds{ds}", dict(frame=fr, ds_edge=ds, dz_fine=dz)))
    for name, kw in runs:
        res, info = build(door=True, **kw)
        r = scf_of(res); r.update(info); r["hotspot"] = hotspot(res); h = hotspot_all(res); r["hotspot_max"] = h["max"]; r["hotspot_max_angle"] = h["angle_deg"]; r["profile"] = h["profile"]
        out[name] = r
        np.save(os.path.join(OUTD, f"door_{name}.npy"), res)
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("profile", "hotspot")}, "mid-side hs", round(r["hotspot"][1]["hs"], 3), flush=True)
    json.dump(out, open(os.path.join(OUTD, "door_scf.json"), "w"), indent=1)


if __name__ == "__main__":
    {"check": check, "scf": run_scf}[sys.argv[1]]()
