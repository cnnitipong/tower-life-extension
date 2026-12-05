"""Task 3: 3D solid weld-notch submodels, IIW effective notch stress (ENS) method (r_ref = 1 mm).

  python fea2_weld_solid.py girth          # (a) girth butt weld slice, aligned and e = 0.1 t, two meshes
  python fea2_weld_solid.py door           # (b) door-frame corner, shell + flat-bar frame + fillet welds
  python fea2_weld_solid.py collect

Meshing: gmsh (OCC), second-order tetrahedra (tetra10, curved); solver: scikit-fem linear elasticity
(ElementTetP2 on MeshTet2), E = 210 GPa, nu = 0.3; stresses by L2 projection onto P2 and read at the
notch-surface nodes. K_w = max principal notch stress / nominal stress.
"""
from __future__ import annotations

import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy.sparse.linalg as spla

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "results", "ideaA", "fea2")
E, NU = 210e3, 0.3          # MPa, lengths in mm
R_NOTCH = 1.0


# ---------------------------------------------------------------- generic helpers
def fillet_line_circle(y0, s_air, C, rho, side, r=R_NOTCH):
    """Fillet of radius r between the horizontal line y = y0 (air on side s_air = +1 above / -1 below)
    and the circle (C, rho) (weld bead, the fillet is outside it). side = -1: toe left of C, +1 right.
    Returns fillet centre F, tangent point on the line T1, tangent point on the circle T2."""
    Fy = y0 + s_air * r
    dx2 = (rho + r) ** 2 - (Fy - C[1]) ** 2
    Fx = C[0] + side * np.sqrt(dx2)
    F = np.array([Fx, Fy])
    T1 = np.array([Fx, y0])
    T2 = C + rho * (F - C) / (rho + r)
    return F, T1, T2


def bead(A, B, h, s_air):
    """Circular bead through chord ends A, B with sagitta h towards s_air (y direction sign)."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    c = np.linalg.norm(B - A)
    Mc = 0.5 * (A + B)
    tvec = (B - A) / c
    n = np.array([-tvec[1], tvec[0]])
    if n[1] * s_air < 0:
        n = -n
    rho = (c ** 2 / 4 + h ** 2) / (2 * h)
    C = Mc - (rho - h) * n
    return C, rho, Mc + h * n


def fe_solve(msh_file, fixed, traction=None, prescribed=None, solver=None):
    """Linear elasticity, scikit-fem P2 on the gmsh tetra10 mesh (curved).
    fixed: list of (mask_fn(x), components) homogeneous Dirichlet on nodes (components 0, 1, 2);
    traction: list of (facet_mask_fn(x), fn(x) -> array (3, ...)) surface tractions [MPa];
    prescribed: (mask_fn(x), fn(X (3, n)) -> (3, n)) non-homogeneous Dirichlet (submodel).
    Returns mesh, P2 nodal displacement (3, n), nodal stress (6, n) by L2 projection, dof count, time."""
    import skfem
    from skfem import asm, LinearForm, FacetBasis, Basis, ElementVector, ElementTetP2, condense, solve
    from skfem.models.elasticity import linear_elasticity, lame_parameters
    t0 = time.time()
    m = skfem.Mesh.load(msh_file)
    e = ElementVector(ElementTetP2())
    b = Basis(m, e)
    lam, mu = lame_parameters(E, NU)
    K = asm(linear_elasticity(lam, mu), b)
    f = np.zeros(K.shape[0])
    for fmask, fn in (traction or []):
        fb = FacetBasis(m, e, facets=m.facets_satisfying(fmask))

        @LinearForm
        def tr(v, w):
            t = fn(w.x)
            return t[0] * v[0] + t[1] * v[1] + t[2] * v[2]
        f += asm(tr, fb)
    D = []
    names = ("u^1", "u^2", "u^3")

    def comp_dofs(dofs, c):
        out = []
        for kind in ("nodal", "edge", "facet"):
            dct = getattr(dofs, kind, {})
            if names[c] in dct:
                out.append(np.asarray(dct[names[c]]))
        return np.concatenate(out) if out else np.array([], int)
    for mask, comps in fixed:
        dofs = b.get_dofs(mask)
        for c in comps:
            D.append(comp_dofs(dofs, c))
    x = np.zeros(K.shape[0])
    if prescribed is not None:
        mask, fn = prescribed
        dofs = b.get_dofs(mask)
        allx = b.doflocs
        for c in range(3):
            dd = comp_dofs(dofs, c)
            x[dd] = fn(allx[:, dd])[c]
            D.append(dd)
    D = np.unique(np.concatenate(D)) if D else np.array([], int)
    u = solve(*condense(K, f, x=x, D=D),
              solver=solver or (lambda A, bb: spla.spsolve(A, bb, permc_spec="MMD_AT_PLUS_A")))
    bs = b.with_element(ElementTetP2())
    gu = b.interpolate(u).grad
    eps = 0.5 * (gu + np.transpose(gu, (1, 0, 2, 3)))
    trc = np.einsum("ii...", eps)
    sig = 2 * mu * eps + lam * np.eye(3)[:, :, None, None] * trc
    S = np.array([bs.project(sig[i, j]) for (i, j) in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))])
    return dict(mesh=m, basis=b, u=u, S=S, ndof=int(K.shape[0]), nel=int(m.nelements), t=time.time() - t0,
                xs=bs.doflocs)


def principal_max(s):
    """s: (6, n) xx yy zz xy yz xz -> max principal."""
    out = np.empty(s.shape[1])
    for i in range(s.shape[1]):
        S = np.array([[s[0, i], s[3, i], s[5, i]], [s[3, i], s[1, i], s[4, i]], [s[5, i], s[4, i], s[2, i]]])
        out[i] = np.linalg.eigvalsh(S)[-1]
    return out


# ---------------------------------------------------------------- (a) girth butt weld slice
T_PL = 35.0                    # plate thickness [mm] (base can 35.1 mm)
GIRTH = dict(w_cap=26.0, h_cap=3.0, w_root=14.0, h_root=2.0, L=350.0, b=0.5)
NOTCH_MESH = {"a": dict(h=R_NOTCH / 4, far=2.5), "b": dict(h=R_NOTCH / 8, far=2.0)}


def girth_geometry(e):
    t, g = T_PL, GIRTH
    L = g["L"]
    Cc, rc, _ = bead((-g["w_cap"] / 2, t / 2), (g["w_cap"] / 2, t / 2 + e), g["h_cap"], +1)
    Cr, rr, _ = bead((-g["w_root"] / 2, -t / 2), (g["w_root"] / 2, -t / 2 + e), g["h_root"], -1)
    toes = {
        "cap_left": fillet_line_circle(t / 2, +1, Cc, rc, -1),
        "cap_right": fillet_line_circle(t / 2 + e, +1, Cc, rc, +1),
        "root_left": fillet_line_circle(-t / 2, -1, Cr, rr, -1),
        "root_right": fillet_line_circle(-t / 2 + e, -1, Cr, rr, +1),
    }
    flank = {k: float(np.degrees(np.arcsin(abs(v[2][0] - (Cc if k.startswith("cap") else Cr)[0]) / (rc if k.startswith("cap") else rr))))
             for k, v in toes.items()}
    return dict(Cc=Cc, rc=rc, Cr=Cr, rr=rr, toes=toes, L=L, e=e, flank_deg=flank)


def girth_mesh(e, mesh_key, fn):
    import gmsh
    G = girth_geometry(e)
    t, L, b = T_PL, G["L"], GIRTH["b"]
    P = NOTCH_MESH[mesh_key]
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    pt = lambda p: occ.addPoint(float(p[0]), float(p[1]), 0.0)
    T = G["toes"]
    seq = []   # list of (kind, data)
    p_bl = pt((-L, -t / 2)); p_br = pt((L, -t / 2 + e)); p_rm = pt((L, e)); p_tr = pt((L, t / 2 + e))
    p_tl = pt((-L, t / 2)); p_lm = pt((-L, 0.0))
    tp = {k: (pt(v[1]), pt(v[2]), pt(v[0])) for k, v in T.items()}      # T1 (line), T2 (bead), centre
    cCc = pt(G["Cc"]); cCr = pt(G["Cr"])
    curves = []
    fillets = []
    curves.append(occ.addLine(p_bl, tp["root_left"][0]))
    a = occ.addCircleArc(tp["root_left"][0], tp["root_left"][2], tp["root_left"][1]); curves.append(a); fillets.append(a)
    curves.append(occ.addCircleArc(tp["root_left"][1], cCr, tp["root_right"][1]))
    a = occ.addCircleArc(tp["root_right"][1], tp["root_right"][2], tp["root_right"][0]); curves.append(a); fillets.append(a)
    curves.append(occ.addLine(tp["root_right"][0], p_br))
    curves.append(occ.addLine(p_br, p_rm)); curves.append(occ.addLine(p_rm, p_tr))
    curves.append(occ.addLine(p_tr, tp["cap_right"][0]))
    a = occ.addCircleArc(tp["cap_right"][0], tp["cap_right"][2], tp["cap_right"][1]); curves.append(a); fillets.append(a)
    curves.append(occ.addCircleArc(tp["cap_right"][1], cCc, tp["cap_left"][1]))
    a = occ.addCircleArc(tp["cap_left"][1], tp["cap_left"][2], tp["cap_left"][0]); curves.append(a); fillets.append(a)
    curves.append(occ.addLine(tp["cap_left"][0], p_tl))
    curves.append(occ.addLine(p_tl, p_lm)); curves.append(occ.addLine(p_lm, p_bl))
    loop = occ.addCurveLoop(curves)
    surf = occ.addPlaneSurface([loop])
    occ.extrude([(2, surf)], 0, 0, b, numElements=[1])
    occ.synchronize()
    # fillet curves after extrusion keep their tags in the base surface
    f = gmsh.model.mesh.field
    d = f.add("Distance"); f.setNumbers(d, "CurvesList", fillets); f.setNumber(d, "Sampling", 200)
    th = f.add("Threshold"); f.setNumber(th, "InField", d)
    f.setNumber(th, "SizeMin", P["h"]); f.setNumber(th, "SizeMax", P["far"])
    f.setNumber(th, "DistMin", 0.4); f.setNumber(th, "DistMax", 12.0)
    f.setAsBackgroundMesh(th)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)
    vols = [v for (dd, v) in gmsh.model.getEntities(3)]
    gmsh.model.addPhysicalGroup(3, vols, 1)
    gmsh.model.mesh.generate(3)
    gmsh.write(fn)
    gmsh.finalize()
    return G


def notch_values(sol, centres, r=R_NOTCH, tol=2e-3, zfilter=None):
    """Max principal stress at P2 nodes on each fillet arc (distance r from its centre in the
    section plane). centres: dict name -> (centre (3,), plane normal axis index or None for xy)."""
    X = sol["xs"]
    s1 = None
    out = {}
    for k, (c, mask_fn) in centres.items():
        d = np.hypot(X[0] - c[0], X[1] - c[1])
        sel = np.where((np.abs(d - r) < tol) & (mask_fn(X) if mask_fn is not None else True))[0]
        if len(sel) == 0:
            out[k] = None
            continue
        sp = principal_max(sol["S"][:, sel])
        i = int(np.argmax(sp))
        out[k] = dict(sigma1=float(sp[i]), x=X[:, sel[i]].tolist(), n_nodes=int(len(sel)))
    return out


def run_girth():
    res = {}
    for e_frac in (0.0, 0.1):
        e = e_frac * T_PL
        for mk in ("a", "b"):
            fn = os.path.join(OUTD, f"girth_e{e_frac:g}_{mk}.msh")
            G = girth_mesh(e, mk, fn)
            t, L = T_PL, G["L"]

            def trac_fn(sign, yc):
                def f(x):
                    sig = 1.0 + 12 * (e / 2 - yc) * (x[1] - yc) / t ** 2
                    return np.array([sign * sig, 0 * x[0], 0 * x[0]])
                return f
            sol = fe_solve(fn,
                           fixed=[(lambda x: (np.abs(x[2]) < 1e-9) | (np.abs(x[2] - GIRTH["b"]) < 1e-9), [2]),
                                  (lambda x: (np.abs(x[0] + L) < 1e-9) & (np.abs(x[1]) < 1e-9), [0, 1]),
                                  (lambda x: (np.abs(x[0] - L) < 1e-9) & (np.abs(x[1] - e) < 1e-9), [1])],
                           traction=[(lambda x: np.abs(x[0] + L) < 1e-9, trac_fn(-1, 0.0)),
                                     (lambda x: np.abs(x[0] - L) < 1e-9, trac_fn(+1, e))])
            cen = {k: (np.r_[v[0], 0.0], None) for k, v in G["toes"].items()}
            nv = notch_values(sol, cen)
            # far-field check: membrane stress at x = -L/2 should be 1
            X = sol["xs"]; sxx = sol["S"][0]
            sel = np.abs(X[0] + L / 2) < 2.0
            r = dict(e_mm=e, mesh=mk, h_notch=NOTCH_MESH[mk]["h"], ndof=sol["ndof"], n_tets=sol["nel"], t_solve=sol["t"],
                     Kw={k: (v["sigma1"] if v else None) for k, v in nv.items()}, where={k: (v["x"] if v else None) for k, v in nv.items()},
                     flank_deg=G["flank_deg"], far_membrane_check=float(np.mean(sxx[sel])))
            r["Kw_max"] = max(v for v in r["Kw"].values() if v is not None)
            res[f"e{e_frac:g}_{mk}"] = r
            np.savez(os.path.join(OUTD, f"girth_e{e_frac:g}_{mk}_sol.npz"), xs=sol["xs"], S=sol["S"],
                     p=sol["mesh"].p, t=sol["mesh"].t, u=sol["u"])
            print(f"e={e_frac} mesh {mk}", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["Kw"].items()}),
                  "ndof", sol["ndof"], "t", round(sol["t"], 1), "far", round(r["far_membrane_check"], 3), flush=True)
    json.dump(res, open(os.path.join(OUTD, "weld_girth.json"), "w"), indent=1)
    return res


# ---------------------------------------------------------------- (b) door-frame corner
# Door opening (fea2_model): rounded rectangle 1.2 m x 3.2 m, corner radius 0.3 m, framed by a flat bar
# 50 mm thick (in plane) x 250 mm radial depth set inside the opening and centred on the wall, attached by
# a fillet weld (leg 14 mm, throat ~10 mm) on each face of the wall.  The root between the cut plate edge and
# the bar is taken as closed (full contact); only the weld toes are analysed.
#
# Stage 1 (global solid): one eighth of the opening (symmetry about the door's vertical centre line, its
#   mid-height and the wall mid-plane), flat developed wall (R = 2.96 m >> door size), wall 1.6 m x 3.2 m
#   around the quarter opening, remote vertical membrane stress 1 MPa; sharp weld toes, mesh 4 mm at the
#   toes.  Gives the IIW type-a hot-spot stresses (0.4t / 1.0t) along the whole plate toe line and the
#   critical location.
# Stage 2 (notch submodel): 30 mm long straight slice of the weld at the critical location with the 1 mm
#   notch radius at the plate toe and the bar toe (mesh r/4), displacements of stage 1 prescribed on the cut
#   faces.  K_w = max principal notch stress / remote stress.
DOOR = dict(hw=600.0, hh=1600.0, rc=300.0, t_bar=50.0, d_bar=250.0, leg=14.0, Xb=1600.0, Yb=3200.0)


def door_t():
    import fea2_model as fm
    return float(fm.t_can(2.2)) * 1e3            # wall thickness at the door [mm]


def door_profile(t, leg=DOOR["leg"], r=R_NOTCH, notch=True, n_max=None, w_max=None, t_bar=DOOR["t_bar"],
                 d_bar=DOOR["d_bar"]):
    """Upper half (w >= 0) of the bar + weld cross-section in (n, w): n outward from the opening edge
    (n < 0 bar, n > 0 plate), w through the wall from the mid-plane.  With n_max the plate strip
    0 <= n <= n_max is included (submodel) and the bar is cut at w_max.  Returns a list of segments
    ('L', p, q) or ('A', p, centre, q)."""
    h = t / 2
    wt = d_bar / 2 if w_max is None else w_max
    s2 = np.sqrt(2.0)
    if notch:
        Cp = np.array([leg + r * (s2 - 1), h + r])          # plate toe fillet centre
        T1p = np.array([Cp[0], h]); T2p = Cp - r * np.array([1, 1]) / s2
        Cb = np.array([r, h + leg + r * (s2 - 1)])          # bar toe fillet centre
        T1b = np.array([0.0, Cb[1]]); T2b = Cb - r * np.array([1, 1]) / s2
    else:
        Cp = Cb = None
        T1p = T2p = np.array([leg, h]); T1b = T2b = np.array([0.0, h + leg])
    segs = []
    pts = []
    if n_max is None:
        pts = [(-t_bar, 0.0), (-t_bar, wt), (0.0, wt), tuple(T1b)]
    else:
        pts = [(-t_bar, 0.0), (n_max, 0.0), (n_max, h), tuple(T1p)]
    for a, b in zip(pts[:-1], pts[1:]):
        segs.append(("L", np.array(a), np.array(b)))
    if n_max is None:
        if notch:
            segs.append(("A", T1b, Cb, T2b))
        segs.append(("L", T2b, T2p))
        if notch:
            segs.append(("A", T2p, Cp, T1p))
        rest = [tuple(T1p), (0.0, h), (0.0, 0.0), (-t_bar, 0.0)]
    else:
        if notch:
            segs.append(("A", T1p, Cp, T2p))
        segs.append(("L", T2p, T2b))
        if notch:
            segs.append(("A", T2b, Cb, T1b))
        rest = [tuple(T1b), (0.0, wt), (-t_bar, wt), (-t_bar, 0.0)]
    for a, b in zip(rest[:-1], rest[1:]):
        segs.append(("L", np.array(a), np.array(b)))
    return segs, dict(Cp=Cp, Cb=Cb, T1p=T1p, T1b=T1b, h=h)


def rr_sdf(x, y, hw=DOOR["hw"], hh=DOOR["hh"], rc=DOOR["rc"]):
    """Signed distance to the rounded-rectangle opening edge (> 0 in the wall)."""
    qx = np.abs(x) - (hw - rc); qy = np.abs(y) - (hh - rc)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rc


def rr_frame(sv):
    """Point on the quarter edge (x >= 0, y >= 0) at arc length sv from (hw, 0), its outward normal and
    tangent (direction of increasing sv), and the region ('side', 'corner', 'top')."""
    hw, hh, rc = DOOR["hw"], DOOR["hh"], DOOR["rc"]
    L1 = hh - rc; La = 0.5 * np.pi * rc
    if sv <= L1:
        return np.array([hw, sv]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), "side"
    if sv <= L1 + La:
        a = (sv - L1) / rc
        c = np.array([hw - rc, hh - rc])
        nrm = np.array([np.cos(a), np.sin(a)])
        return c + rc * nrm, nrm, np.array([-np.sin(a), np.cos(a)]), "corner"
    return np.array([hw - rc - (sv - L1 - La), hh]), np.array([0.0, 1.0]), np.array([-1.0, 0.0]), "top"


def door_global_mesh(fn, t, h_toe=4.0, h_far=40.0, grow=0.25):
    import gmsh
    hw, hh, rc, Xb, Yb = DOOR["hw"], DOOR["hh"], DOOR["rc"], DOOR["Xb"], DOOR["Yb"]
    segs, info = door_profile(t, notch=False)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ

    def profile_surface(map_fn):
        cs = []
        for sg in segs:
            p, q = map_fn(sg[1]), map_fn(sg[2])
            cs.append(occ.addLine(occ.addPoint(*p), occ.addPoint(*q)))
        return occ.addPlaneSurface([occ.addCurveLoop(cs)])
    # piece 1: vertical side, profile in the plane y = 0
    s1 = profile_surface(lambda p: (hw + p[0], 0.0, p[1]))
    v1 = occ.extrude([(2, s1)], 0, hh - rc, 0)
    s2 = profile_surface(lambda p: (hw + p[0], hh - rc, p[1]))
    v2 = occ.revolve([(2, s2)], hw - rc, hh - rc, 0, 0, 0, 1, np.pi / 2)
    s3 = profile_surface(lambda p: (hw - rc, hh + p[0], p[1]))
    v3 = occ.extrude([(2, s3)], -(hw - rc), 0, 0)
    vols = [(3, v[1]) for v in v1 + v2 + v3 if v[0] == 3]
    # wall: box minus the opening (rounded rectangle offset by 0)
    box = occ.addBox(0, 0, 0, Xb, Yb, t / 2)
    hole = occ.addRectangle(-hw, -hh, 0, 2 * hw, 2 * hh, roundedRadius=rc)
    hv = occ.extrude([(2, hole)], 0, 0, t / 2)
    hv = [(3, v[1]) for v in hv if v[0] == 3]
    wall, _ = occ.cut([(3, box)], hv)
    out, _ = occ.fragment(wall, vols)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [v[1] for v in gmsh.model.getEntities(3)], 1)

    def cb(dim, tag, x, y, z, lc):
        n = rr_sdf(x, y)
        d = np.hypot(n - DOOR["leg"], z - t / 2)          # distance to the plate toe line
        db = np.hypot(n, z - t / 2 - DOOR["leg"])         # bar toe
        return float(min(h_far, h_toe + grow * min(d, db)))
    gmsh.model.mesh.setSizeCallback(cb)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)
    gmsh.model.mesh.generate(3)
    gmsh.write(fn)
    gmsh.finalize()


def _solver():
    try:
        import pypardiso
        return lambda A, b: pypardiso.spsolve(A.tocsr(), b)
    except ImportError:
        return lambda A, b: spla.spsolve(A, b, permc_spec="MMD_AT_PLUS_A")


def door_global(t, h_toe=4.0):
    fn = os.path.join(OUTD, f"door_global_h{h_toe:g}.msh")
    t0 = time.time()
    door_global_mesh(fn, t, h_toe=h_toe)
    tm = time.time() - t0
    Yb, tol = DOOR["Yb"], 1e-6
    sol = fe_solve(fn, fixed=[(lambda x: np.abs(x[0]) < tol, [0]), (lambda x: np.abs(x[1]) < tol, [1]),
                              (lambda x: np.abs(x[2]) < tol, [2])],
                   traction=[(lambda x: np.abs(x[1] - Yb) < tol, lambda x: np.array([0 * x[0], 1.0 + 0 * x[0], 0 * x[0]]))],
                   solver=_solver())
    sol["t_mesh"] = tm
    return sol


def probe(sol, field, pts):
    """Interpolate a P2 nodal field (k, ndof_scalar) or the displacement at points (3, n); points outside
    the mesh take the nearest node value."""
    from skfem import ElementTetP2
    from scipy.spatial import cKDTree
    bs = sol["basis"].with_element(ElementTetP2())
    pts = np.atleast_2d(pts)
    out = np.full((field.shape[0], pts.shape[1]), np.nan)
    try:
        P = bs.probes(pts)
        out = (P @ field.T).T
    except Exception:
        tree = cKDTree(sol["xs"].T)
        for j in range(pts.shape[1]):
            try:
                out[:, j] = (bs.probes(pts[:, j:j + 1]) @ field.T).T[:, 0]
            except Exception:
                out[:, j] = field[:, tree.query(pts[:, j])[1]]
    return out


def disp_field(sol):
    """Displacement as a (3, n_scalar_dofs) field on the scalar P2 basis (same order as the stresses)."""
    return np.array([f for f, _ in sol["basis"].split(sol["u"])])


def hotspot_scan(sol, t, ds=10.0):
    """IIW type-a hot-spot stresses at the plate toe (0.4t / 1.0t on the wall surface) along the edge:
    components normal (perpendicular to the weld) and tangential (parallel)."""
    hw, hh, rc = DOOR["hw"], DOOR["hh"], DOOR["rc"]
    per = (hh - rc) + 0.5 * np.pi * rc + (hw - rc)
    svals = np.arange(0.0, per + 1e-9, ds)
    rows = []
    P04, P10 = [], []
    for sv in svals:
        p, nrm, tng, reg = rr_frame(sv)
        for d, L in ((0.4, P04), (1.0, P10)):
            q = p + nrm * (DOOR["leg"] + d * t)
            L.append([q[0], q[1], t / 2 - 1e-6])
    S04 = probe(sol, sol["S"], np.array(P04).T)
    S10 = probe(sol, sol["S"], np.array(P10).T)
    for j, sv in enumerate(svals):
        p, nrm, tng, reg = rr_frame(sv)

        def comp(Sv, a):
            sxx, syy, sxy = Sv[0], Sv[1], Sv[3]
            return sxx * a[0] ** 2 + syy * a[1] ** 2 + 2 * sxy * a[0] * a[1]
        hn = 1.67 * comp(S04[:, j], nrm) - 0.67 * comp(S10[:, j], nrm)
        ht = 1.67 * comp(S04[:, j], tng) - 0.67 * comp(S10[:, j], tng)
        # in-plane principal of the extrapolated surface stress
        sx = 1.67 * S04[0, j] - 0.67 * S10[0, j]; sy = 1.67 * S04[1, j] - 0.67 * S10[1, j]
        sxy = 1.67 * S04[3, j] - 0.67 * S10[3, j]
        p1 = 0.5 * (sx + sy) + np.hypot(0.5 * (sx - sy), sxy)
        ang = float(np.degrees(np.arctan2(p[1], p[0] - 0)))
        rows.append(dict(s=float(sv), x=float(p[0]), y=float(p[1]), region=reg, hs_perp=float(hn),
                         hs_par=float(ht), hs_p1=float(p1)))
    return rows


def door_submodel(gsol, t, sv, half_len=15.0, n_max=60.0, w_max=60.0, h_n=R_NOTCH / 4, h_far=4.0, grow=0.3):
    """Straight slice of the weld (length 2 half_len) at edge position sv with 1 mm notches."""
    import gmsh
    p0, nrm, tng, reg = rr_frame(sv)
    segs, info = door_profile(t, n_max=n_max, w_max=w_max)
    fn = os.path.join(OUTD, f"door_sub_s{sv:.0f}.msh")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    # local coordinates: X = n, Y = along the weld (tangent), Z = w
    cs, fil = [], []
    for sg in segs:
        if sg[0] == "L":
            c = occ.addLine(occ.addPoint(sg[1][0], -half_len, sg[1][1]), occ.addPoint(sg[2][0], -half_len, sg[2][1]))
        else:
            c = occ.addCircleArc(occ.addPoint(sg[1][0], -half_len, sg[1][1]), occ.addPoint(sg[2][0], -half_len, sg[2][1]),
                                 occ.addPoint(sg[3][0], -half_len, sg[3][1]))
            fil.append(c)
        cs.append(c)
    srf = occ.addPlaneSurface([occ.addCurveLoop(cs)])
    occ.extrude([(2, srf)], 0, 2 * half_len, 0)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [v[1] for v in gmsh.model.getEntities(3)], 1)
    Cp, Cb = info["Cp"], info["Cb"]

    def cb(dim, tag, x, y, z, lc):
        d = min(np.hypot(x - Cp[0], z - Cp[1]), np.hypot(x - Cb[0], z - Cb[1])) - R_NOTCH
        return float(min(h_far, h_n + grow * max(d, 0.0)))
    gmsh.model.mesh.setSizeCallback(cb)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)
    gmsh.model.mesh.generate(3)
    gmsh.write(fn)
    gmsh.finalize()
    U = disp_field(gsol)
    tol = 1e-6

    def to_global(X):
        g = np.empty_like(X)
        g[0] = p0[0] + X[0] * nrm[0] + X[1] * tng[0]
        g[1] = p0[1] + X[0] * nrm[1] + X[1] * tng[1]
        g[2] = X[2]
        return g

    def presc(X):
        ug = probe(gsol, U, to_global(X))
        ul = np.empty_like(ug)
        ul[0] = ug[0] * nrm[0] + ug[1] * nrm[1]
        ul[1] = ug[0] * tng[0] + ug[1] * tng[1]
        ul[2] = ug[2]
        return ul
    cut = lambda x: ((np.abs(x[0] - n_max) < tol) | (np.abs(np.abs(x[1]) - half_len) < tol) |   # noqa: E731
                     ((np.abs(x[2] - w_max) < tol) & (x[0] < 1e-9)))
    sol = fe_solve(fn, fixed=[(lambda x: np.abs(x[2]) < tol, [2])], prescribed=(cut, presc), solver=_solver())
    # notch read-out over the middle third of the slice (away from the cut ends)
    mid = lambda X: np.abs(X[1]) < half_len / 3                                                     # noqa: E731
    X = sol["xs"]
    out = {}
    for k, C in (("plate_toe", Cp), ("bar_toe", Cb)):
        dd = np.hypot(X[0] - C[0], X[2] - C[1])
        sel = np.where((np.abs(dd - R_NOTCH) < 2e-3) & mid(X))[0]
        s1 = principal_max(sol["S"][:, sel])
        i = int(np.argmax(s1))
        out[k] = dict(sigma1=float(s1[i]), x_local=X[:, sel[i]].tolist(), n_nodes=int(len(sel)))
    # consistency: surface stress of the wall at n = 40 mm (local) vs stage 1
    q = np.array([[40.0], [0.0], [t / 2 - 1e-6]])
    s_loc = probe(sol, sol["S"], q)[:, 0]
    s_glb = probe(gsol, gsol["S"], to_global(q))[:, 0]
    tt = lambda Sv, a: Sv[0] * a[0] ** 2 + Sv[1] * a[1] ** 2 + 2 * Sv[3] * a[0] * a[1]               # noqa: E731
    out["check_wall_stress_par_sub_vs_global"] = [float(s_loc[1]), float(tt(s_glb, tng))]
    out["check_wall_stress_perp_sub_vs_global"] = [float(s_loc[0]), float(tt(s_glb, nrm))]
    out.update(s=float(sv), region=reg, ndof=sol["ndof"], n_tets=sol["nel"], t_solve=sol["t"], h_notch=h_n)
    np.savez(os.path.join(OUTD, f"door_sub_s{sv:.0f}_sol.npz"), xs=sol["xs"], S=sol["S"], p=sol["mesh"].p,
             t=sol["mesh"].t)
    return out


def run_door(h_toe=4.0, h_n=R_NOTCH / 4):
    t = door_t()
    g = door_global(t, h_toe)
    print("door global ndof", g["ndof"], "tets", g["nel"], "t", round(g["t"], 1), flush=True)
    rows = hotspot_scan(g, t)
    np.savez(os.path.join(OUTD, f"door_global_h{h_toe:g}_sol.npz"), xs=g["xs"], S=g["S"], p=g["mesh"].p,
             t=g["mesh"].t, u=g["u"])
    hp = np.array([r["hs_p1"] for r in rows]); hpar = np.array([r["hs_par"] for r in rows])
    hperp = np.array([r["hs_perp"] for r in rows])
    k1, k2, k3 = int(np.argmax(hp)), int(np.argmax(hpar)), int(np.argmax(np.abs(hperp)))
    res = dict(t_wall_mm=t, geometry=DOOR, notch_radius_mm=R_NOTCH, global_=dict(
        ndof=g["ndof"], n_tets=g["nel"], t_solve=g["t"], t_mesh=g["t_mesh"], h_toe=h_toe,
        hs_p1_max=float(hp[k1]), at_p1=rows[k1], hs_par_max=float(hpar[k2]), at_par=rows[k2],
        hs_perp_absmax=float(hperp[k3]), at_perp=rows[k3],
        side_mid=[r for r in rows if r["region"] == "side" and abs(r["y"] - 0.0) < 1e-9][0], scan=rows))
    print("door hot-spot max p1", round(hp[k1], 3), rows[k1]["region"], rows[k1]["s"],
          "par", round(hpar[k2], 3), "perp", round(hperp[k3], 3), flush=True)
    # notch submodels: at the hot-spot maximum and at the side mid-height (the tower.py door detail)
    subs = {}
    for key, sv in (("at_max", rows[k1]["s"]), ("side_mid", 0.0 + 15.0)):
        r = door_submodel(g, t, sv, h_n=h_n)
        r["hs_p1_global_here"] = float(np.interp(sv, [q["s"] for q in rows], hp))
        r["Kw_over_hs"] = r["plate_toe"]["sigma1"] / max(r["hs_p1_global_here"], 1e-9)
        subs[key] = r
        print("door notch", key, json.dumps({k: (round(v["sigma1"], 3) if isinstance(v, dict) else v)
                                             for k, v in r.items() if k in ("plate_toe", "bar_toe", "s", "ndof")}),
              "checks", r["check_wall_stress_par_sub_vs_global"], flush=True)
    res["notch"] = subs
    res["Kw_plate_toe_max"] = max(v["plate_toe"]["sigma1"] for v in subs.values())
    json.dump(res, open(os.path.join(OUTD, "weld_door.json"), "w"), indent=1)
    return res


def collect():
    """weld_summary.json from weld_girth.json and weld_door.json; ENS-equivalent SCFs:
    the ENS check (FAT 225 at 2e6, m = 3) is equivalent to the nominal check with FAT_d and
    SCF_eq = K_w * FAT_d / 225."""
    import tower
    fat = {q["kind"]: q["FAT"] for q in tower.details()}
    scf = {q["kind"]: q["SCF"] for q in tower.details()}
    out = {}
    fg = os.path.join(OUTD, "weld_girth.json")
    if os.path.exists(fg):
        G = json.load(open(fg))
        g = {k: v["Kw_max"] for k, v in G.items()}
        out["girth"] = dict(Kw=g, mesh_change_aligned=(g.get("e0_b", np.nan) / g.get("e0_a", np.nan) - 1)
                            if "e0_b" in g else None,
                            Kw_design=max(g.get("e0.1_b", g.get("e0.1_a", 0)), g.get("e0_b", g.get("e0_a", 0))),
                            FAT_nominal=fat["girth"], SCF_assumed=scf["girth"])
        out["girth"]["SCF_eq_ENS"] = out["girth"]["Kw_design"] * fat["girth"] / 225.0
    fd = os.path.join(OUTD, "weld_door.json")
    if os.path.exists(fd):
        D = json.load(open(fd))
        out["door"] = dict(hs_p1_max=D["global_"]["hs_p1_max"], at=D["global_"]["at_p1"],
                           hs_par_side_mid=D["global_"]["side_mid"]["hs_par"],
                           Kw={k: v["plate_toe"]["sigma1"] for k, v in D["notch"].items()},
                           Kw_bar_toe={k: v["bar_toe"]["sigma1"] for k, v in D["notch"].items()},
                           Kw_over_hs={k: v["Kw_over_hs"] for k, v in D["notch"].items()},
                           FAT_nominal=fat["door"], SCF_assumed=scf["door"])
        out["door"]["SCF_eq_ENS"] = max(out["door"]["Kw"].values()) * fat["door"] / 225.0
    json.dump(out, open(os.path.join(OUTD, "weld_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "girth":
        run_girth()
    elif sys.argv[1] == "door":
        run_door(*(float(a) for a in sys.argv[2:4]))
    elif sys.argv[1] == "collect":
        collect()
