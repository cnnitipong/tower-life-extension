from __future__ import annotations

import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import tower

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "results", "ideaA", "fea2")
os.makedirs(OUTD, exist_ok=True)

E, NU = 210e9, 0.3
FY = 355e6
RHO = tower.RHO
H = tower.H_TOWER
N_CAN = 20
Z_GIRTH = [k * H / N_CAN for k in range(1, N_CAN)]
Z_FLANGE = [29.2, 58.4]
Z_HS_GIRTH = 3 * H / N_CAN
Z_DOOR = (0.6, 3.8)
W_DOOR = 1.2
R_CORNER = 0.3
TH_DOOR = np.pi
D_FR, T_FR = 0.25, 0.05
FL_B, FL_H = 0.25, 0.22
G_ACC = 9.81

MESHES = {
    "M1": dict(h_far=0.32, h_buck=0.13, h_door=0.08, h_edge=0.018, h_line=0.012, grow=0.22),
    "M2": dict(h_far=0.26, h_buck=0.095, h_door=0.06, h_edge=0.012, h_line=0.008, grow=0.20),
}
BUCK_Z, BUCK_ANG = 32.0, np.deg2rad(80.0)
LINE_ANG = np.deg2rad(12.0)
ALGO = 8


def t_can(z):
    z = np.asarray(z, float)
    k = np.clip(np.floor(z / (H / N_CAN)), 0, N_CAN - 1)
    return tower.geometry((k + 0.5) * H / N_CAN)[1]


def R_mid(z):
    D, t = tower.geometry(z)
    return (D - t) / 2


def door_distance(s, z):
    hw, z0, z1, r = W_DOOR / 2, Z_DOOR[0], Z_DOOR[1], R_CORNER
    cz = 0.5 * (z0 + z1); hh = 0.5 * (z1 - z0)
    qx = np.abs(s) - (hw - r); qz = np.abs(z - cz) - (hh - r)
    out = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0)
    return out - r


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def size_field(x, y, z, P, door=True):
    th = np.arctan2(y, x)
    R = R_mid(z)
    g = P["grow"]
    h = P["h_far"]
    dth = wrap(th - TH_DOOR)
    da = max(abs(dth) - BUCK_ANG, 0.0) * R
    dz = max(z - BUCK_Z, 0.0)
    h = min(h, P["h_buck"] + g * np.hypot(da, dz))
    if door:
        d = door_distance(dth * R, z)
        h = min(h, P["h_edge"] + 1.6 * g * max(d, 0.0))
        h = min(h, P["h_door"] + g * max(d - 1.0, 0.0))
    for zl in (0.0, Z_HS_GIRTH) + tuple(Z_FLANGE):
        for a0 in ((0.0, np.pi) if zl == 0.0 else (0.0,)):
            da = max(abs(wrap(th - a0)) - LINE_ANG, 0.0) * R
            h = min(h, P["h_line"] + 1.5 * g * np.hypot(da, abs(z - zl)))
    return h


def make_mesh(name="M1", door=True, verbose=False):
    fn = os.path.join(OUTD, f"mesh_{name}{'' if door else '_nodoor'}.npz")
    if os.path.exists(fn):
        d = dict(np.load(fn, allow_pickle=True))
        return {k: (v.item() if v.dtype == object and v.shape == () else v) for k, v in d.items()}
    import gmsh
    from scipy.spatial import cKDTree
    P = MESHES[name]
    t0 = time.time()
    R0, R1 = float(R_mid(0.0)), float(R_mid(H))
    kk = (R0 - R1) / H
    za = R0 / kk
    sf = np.sqrt(1 + kk ** 2)
    cc = kk / sf
    PSI = 2 * np.pi * cc
    rho = lambda zz: (za - zz) * sf

    def to3d(px, py):
        r = np.hypot(px, py); ps = np.arctan2(py, px)
        zz = za - r / sf
        th = ps / cc
        Rz = R_mid(zz)
        return Rz * np.cos(th), Rz * np.sin(th), zz

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("tower")
    geo = gmsh.model.geo
    zs = sorted(set([0.0, H] + [round(v, 6) for v in Z_GIRTH] + Z_FLANGE))
    org = geo.addPoint(0, 0, 0)
    arcs, lft, rgt = [], [], []
    pts = []
    for zz in zs:
        r = rho(zz)
        pa = geo.addPoint(r, 0, 0); pb = geo.addPoint(r * np.cos(PSI), r * np.sin(PSI), 0)
        pts.append((pa, pb))
        arcs.append(geo.addCircleArc(pa, org, pb))
    door_curves = []
    for i in range(len(zs) - 1):
        l0 = geo.addLine(pts[i][0], pts[i + 1][0])
        l1 = geo.addLine(pts[i][1], pts[i + 1][1])
        lft.append(l0); rgt.append(l1)
        loop = geo.addCurveLoop([arcs[i], l1, -arcs[i + 1], -l0])
        holes = []
        if door and i == 0:
            psd = cc * TH_DOOR
            def P2(sv, zv):
                r = rho(zv); a = psd + sv / r
                return r * np.cos(a), r * np.sin(a)
            hw, z0, z1, rc = W_DOOR / 2, Z_DOOR[0], Z_DOOR[1], R_CORNER
            def pt(sv, zv):
                x, y = P2(sv, zv); return geo.addPoint(x, y, 0)
            c1 = pt(hw - rc, z0 + rc); c2 = pt(hw - rc, z1 - rc); c3 = pt(-hw + rc, z1 - rc); c4 = pt(-hw + rc, z0 + rc)
            a1 = pt(hw - rc, z0); b1 = pt(hw, z0 + rc)
            a2 = pt(hw, z1 - rc); b2 = pt(hw - rc, z1)
            a3 = pt(-hw + rc, z1); b3 = pt(-hw, z1 - rc)
            a4 = pt(-hw, z0 + rc); b4 = pt(-hw + rc, z0)
            cs = [geo.addCircleArc(a1, c1, b1), geo.addLine(b1, a2), geo.addCircleArc(a2, c2, b2), geo.addLine(b2, a3),
                  geo.addCircleArc(a3, c3, b3), geo.addLine(b3, a4), geo.addCircleArc(a4, c4, b4), geo.addLine(b4, a1)]
            door_curves = cs
            holes = [geo.addCurveLoop(cs)]
        geo.addPlaneSurface([loop] + holes)
    geo.synchronize()
    T = [np.cos(PSI), -np.sin(PSI), 0, 0, np.sin(PSI), np.cos(PSI), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    gmsh.model.mesh.setPeriodic(1, rgt, lft, T)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", ALGO)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
    gmsh.option.setNumber("Mesh.MeshSizeMax", P["h_far"])

    def cb(dim, tag, x, y, z, lc):
        X, Y, Z = to3d(x, y)
        return min(lc, size_field(X, Y, Z, P, door))
    gmsh.model.mesh.setSizeCallback(cb)
    gmsh.model.mesh.generate(2)
    tags, pxyz, _ = gmsh.model.mesh.getNodes()
    pxyz = pxyz.reshape(-1, 3)
    X3 = np.c_[to3d(pxyz[:, 0], pxyz[:, 1])]
    X3 = np.array(to3d(pxyz[:, 0], pxyz[:, 1])).T
    tree = cKDTree(X3)
    pairs = tree.query_pairs(1e-7)
    parent = np.arange(len(X3))
    for a, b in pairs:
        ra, rb = parent[a], parent[b]
        parent[max(a, b)] = min(ra, rb)
    keep = np.unique(parent)
    newid = -np.ones(len(X3), int); newid[keep] = np.arange(len(keep))
    gid = newid[parent]
    xyz = X3[keep]
    idx = {int(t): int(gid[i]) for i, t in enumerate(tags)}
    quads, tris = [], []
    for dim, s in gmsh.model.getEntities(2):
        et, _, en = gmsh.model.mesh.getElements(2, s)
        for typ, conn in zip(et, en):
            conn = np.array([idx[int(c)] for c in conn])
            if typ == 3:
                quads.append(conn.reshape(-1, 4))
            elif typ == 2:
                tris.append(conn.reshape(-1, 3))
    quads = np.vstack(quads) if quads else np.zeros((0, 4), int)
    tris = np.vstack(tris) if tris else np.zeros((0, 3), int)
    seg = []
    for c in door_curves:
        et, _, en = gmsh.model.mesh.getElements(1, c)
        seg.append(np.array([idx[int(v)] for v in en[0]]).reshape(-1, 2))
    seg = np.vstack(seg) if seg else np.zeros((0, 2), int)
    gmsh.finalize()
    used = np.unique(np.r_[quads.ravel(), tris.ravel()])
    ren = -np.ones(len(xyz), int); ren[used] = np.arange(len(used))
    xyz = xyz[used]; quads = ren[quads]; tris = ren[tris]; seg = ren[seg]
    def orient(conn):
        X = xyz[conn]
        n = np.cross(X[:, 1] - X[:, 0], X[:, -1] - X[:, 0])
        c = X.mean(1); rad = c.copy(); rad[:, 2] = 0
        flip = np.einsum("ij,ij->i", n, rad) < 0
        conn = conn.copy()
        conn[flip] = conn[flip][:, ::-1]
        return conn
    quads = orient(quads); tris = orient(tris)
    z = xyz[:, 2]
    th = np.arctan2(xyz[:, 1], xyz[:, 0])
    base = np.where(np.abs(z) < 1e-6)[0]
    top = np.where(np.abs(z - H) < 1e-6)[0]
    rings = []
    for zf in Z_FLANGE:
        r = np.where(np.abs(z - zf) < 1e-6)[0]
        rings.append(r[np.argsort(th[r])])
    top = top[np.argsort(th[top])]
    out = dict(xyz=xyz, quads=quads, tris=tris, door_seg=seg, base=base, top=top,
               ring1=rings[0], ring2=rings[1], name=name, door=door, t_mesh=time.time() - t0)
    np.savez(fn, **out)
    return out


def elem_info(m):
    xyz = m["xyz"]
    conns = [c for c in m["quads"]] + [c for c in m["tris"]]
    n_q = len(m["quads"])
    cen = np.array([xyz[c].mean(0) for c in conns])
    t = t_can(cen[:, 2])
    e3 = []
    for c in conns:
        X = xyz[c]
        if len(c) == 4:
            n = np.cross(X[2] - X[0], X[3] - X[1])
        else:
            n = np.cross(X[1] - X[0], X[2] - X[0])
        e3.append(n / np.linalg.norm(n))
    e3 = np.array(e3)
    ez = np.array([0, 0, 1.0])
    e1 = ez[None, :] - e3 * (e3 @ ez)[:, None]
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(e3, e1)
    area = []
    for c in conns:
        X = xyz[c]
        if len(c) == 4:
            area.append(0.5 * np.linalg.norm(np.cross(X[2] - X[0], X[3] - X[1])))
        else:
            area.append(0.5 * np.linalg.norm(np.cross(X[1] - X[0], X[2] - X[0])))
    return dict(conns=conns, n_q=n_q, cen=cen, t=t, e1=e1, e2=e2, e3=e3, area=np.array(area))


def storm_loads():
    W0 = tower.section(0.0)[2]
    Mb = 0.40 * FY * W0
    F = Mb / tower.H_HUB
    return dict(Mb=float(Mb), F=float(F), M_top=float(F * (tower.H_HUB - H)), W0=float(W0),
                G_rna=float(tower.M_RNA * G_ACC))


def nominal_stress(z, theta, F, with_gravity=False):
    D, _ = tower.geometry(z)
    t = t_can(z)
    I = np.pi / 8 * (D - t) ** 3 * t
    R = (D - t) / 2
    M = F * (tower.H_HUB - z)
    return M * (R * np.cos(theta)) / I


def build_ops(m, nonlinear=False, frame=True, thin=1.0, imperf=None, n_layers=5, corot=None, mass=True,
              rings=True):
    import openseespy.opensees as ops
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    xyz = m["xyz"] + (0.0 if imperf is None else imperf)
    nn = len(xyz)
    for i, p in enumerate(xyz):
        ops.node(i + 1, float(p[0]), float(p[1]), float(p[2]))
    for b in m["base"]:
        ops.fix(int(b) + 1, 1, 1, 1, 1, 1, 1)
    if corot is None:
        corot = nonlinear
    sec_of_can = {}
    for k in range(N_CAN):
        tk = float(tower.geometry((k + 0.5) * H / N_CAN)[1] * thin)
        tag = k + 1
        if nonlinear:
            ops.nDMaterial("J2PlateFibre", 100 + tag, E, NU, FY, 0.0, 0.0)
            ops.section("LayeredShell", tag, n_layers, *([100 + tag, tk / n_layers] * n_layers))
        else:
            ops.section("ElasticMembranePlateSection", tag, E, NU, tk, RHO if mass else 0.0)
        sec_of_can[k] = tag
    ei = elem_info(m)
    kcan = np.clip(np.floor(ei["cen"][:, 2] / (H / N_CAN)), 0, N_CAN - 1).astype(int)
    extra = ["-corotational"] if corot else []
    for e, c in enumerate(ei["conns"]):
        nodes = [int(v) + 1 for v in c]
        if len(c) == 4:
            ops.element("ASDShellQ4", e + 1, *nodes, sec_of_can[kcan[e]], *extra, "-local", 0.0, 0.0, 1.0)
        else:
            ops.element("ASDShellT3", e + 1, *nodes, sec_of_can[kcan[e]], *extra, "-local", 0.0, 0.0, 1.0)
    ne = len(ei["conns"])
    G = E / (2 * (1 + NU))
    tag = ne + 1
    tt = 1
    beams = []
    btrans = "Corotational" if corot else "Linear"

    def beam(a, b, A, Iy, Iz, J, vecxz, kind):
        nonlocal tag, tt
        ops.geomTransf(btrans, tt, *[float(v) for v in vecxz])
        ops.element("elasticBeamColumn", tag, a, b, A, E, G, J, Iy, Iz, tt)
        beams.append((tag, a, b, kind))
        tag += 1; tt += 1
    if frame and len(m["door_seg"]):
        A = D_FR * T_FR * thin ** 0
        Iy = T_FR * D_FR ** 3 / 12; Iz = D_FR * T_FR ** 3 / 12; J = D_FR * T_FR ** 3 / 3
        for a, b in m["door_seg"]:
            xa, xb = xyz[a], xyz[b]
            mid = 0.5 * (xa + xb); rad = np.array([mid[0], mid[1], 0.0]); rad /= np.linalg.norm(rad)
            ax = (xb - xa) / np.linalg.norm(xb - xa)
            beam(int(a) + 1, int(b) + 1, A, Iy, Iz, J, rad - ax * (rad @ ax), "frame")
    nid = nn + 1
    ring_nodes = []
    if rings:
        A = FL_B * FL_H; Iy = FL_B * FL_H ** 3 / 12; Iz = FL_H * FL_B ** 3 / 12; J = 0.155 * FL_B * FL_H ** 3
        for rk in ("ring1", "ring2"):
            rr = m[rk]
            new = []
            for v in rr:
                p = xyz[v]; rad = np.array([p[0], p[1], 0.0]); rad /= np.linalg.norm(rad)
                e = FL_B / 2 + t_can(p[2]) / 2
                q = p - e * rad
                ops.node(nid, float(q[0]), float(q[1]), float(q[2]))
                new.append(nid)
                beam(int(v) + 1, nid, 0.05, 1e-3, 1e-3, 1e-3, (0, 0, 1), "link")
                nid += 1
            for i in range(len(new)):
                a, b = new[i], new[(i + 1) % len(new)]
                beam(a, b, A, Iy, Iz, J, (0, 0, 1), "ring")
            ring_nodes.append(new)
    master = nid
    ops.node(master, 0.0, 0.0, float(H))
    for v in m["top"]:
        beam(master, int(v) + 1, 0.1, 0.01, 0.01, 0.01, (0, 0, 1), "spoke")
    if mass:
        ops.mass(master, tower.M_RNA, tower.M_RNA, tower.M_RNA, 0.0, 0.0, 0.0)
    return dict(n_shell=ne, beams=beams, master=master, ring_nodes=ring_nodes, n_nodes=master, ei=ei, xyz=xyz)


def lumped_mass_nodes(m, thin=1.0):
    ei = elem_info(m)
    mn = np.zeros(len(m["xyz"]))
    for c, a, t in zip(ei["conns"], ei["area"], ei["t"]):
        mn[c] += RHO * t * thin * a / len(c)
    return mn


def apply_storm(ops, info, F, M_top, sign=-1.0):
    ops.load(info["master"], sign * F, 0.0, 0.0, 0.0, sign * M_top, 0.0)


def apply_gravity(ops, info, m, thin=1.0):
    mn = lumped_mass_nodes(m, thin)
    for i, w in enumerate(mn):
        if w > 0:
            ops.load(i + 1, 0.0, 0.0, -w * G_ACC, 0.0, 0.0, 0.0)
    ops.load(info["master"], 0.0, 0.0, -tower.M_RNA * G_ACC, 0.0, 0.0, 0.0)


def shell_stresses(ops, info):
    out = np.zeros((info["n_shell"], 6))
    for e in range(info["n_shell"]):
        r = np.array(ops.eleResponse(e + 1, "stresses")).reshape(-1, 8)
        out[e] = r[:, :6].mean(0)
    return out


def surface_stress(res, t):
    N11, N22, N12, M11, M22, M12 = res.T
    f = lambda N, M: np.c_[N / t + 6 * M / t ** 2, N / t - 6 * M / t ** 2]
    return dict(s11=f(N11, M11), s22=f(N22, M22), s12=f(N12, M12))


def element_stiffness_ops(m, info_kwargs=None, frame=True, thin=1.0, rings=True):
    import openseespy.opensees as ops
    import scipy.sparse as sp
    full = build_ops(m, nonlinear=False, frame=frame, thin=thin, mass=False, rings=rings)
    xyz_all = {}
    ne = full["n_shell"]
    elems = []
    for e in range(ne):
        nodes = ops.eleNodes(e + 1)
        elems.append(("shell", nodes))
    for (tag, a, b, kind) in full["beams"]:
        elems.append((kind, [a, b], tag))
    coords = {n: ops.nodeCoord(n) for n in ops.getNodeTags()}
    ei = full["ei"]
    kcan = np.clip(np.floor(ei["cen"][:, 2] / (H / N_CAN)), 0, N_CAN - 1).astype(int)
    beams = full["beams"]
    G = E / (2 * (1 + NU))
    A_f = D_FR * T_FR; Iy_f = T_FR * D_FR ** 3 / 12; Iz_f = D_FR * T_FR ** 3 / 12; J_f = D_FR * T_FR ** 3 / 3
    A_r = FL_B * FL_H; Iy_r = FL_B * FL_H ** 3 / 12; Iz_r = FL_H * FL_B ** 3 / 12; J_r = 0.155 * FL_B * FL_H ** 3
    props = {"frame": (A_f, Iy_f, Iz_f, J_f), "ring": (A_r, Iy_r, Iz_r, J_r), "link": (0.05, 1e-3, 1e-3, 1e-3),
             "spoke": (0.1, 0.01, 0.01, 0.01)}
    rows, cols, vals = [], [], []

    def micro(X, kind, sec_t=None, vecxz=None, prop=None):
        ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
        for i, x in enumerate(X):
            ops.node(i + 1, *map(float, x))
        if kind == "shell":
            ops.section("ElasticMembranePlateSection", 1, E, NU, float(sec_t), 0.0)
            if len(X) == 4:
                ops.element("ASDShellQ4", 1, 1, 2, 3, 4, 1, "-local", 0.0, 0.0, 1.0)
            else:
                ops.element("ASDShellT3", 1, 1, 2, 3, 1, "-local", 0.0, 0.0, 1.0)
        else:
            ops.geomTransf("Linear", 1, *[float(v) for v in vecxz])
            A, Iy, Iz, J = prop
            ops.element("elasticBeamColumn", 1, 1, 2, A, E, G, J, Iy, Iz, 1)
        ops.timeSeries("Constant", 1); ops.pattern("Plain", 1, 1)
        ops.system("FullGeneral"); ops.numberer("Plain"); ops.constraints("Plain")
        ops.integrator("LoadControl", 0.0); ops.algorithm("Linear"); ops.analysis("Static")
        ops.analyze(1)
        n = 6 * len(X)
        return np.array(ops.printA("-ret")).reshape(n, n)

    vec = []
    xyz = full["xyz"]
    for (tag, a, b, kind) in beams:
        xa, xb = np.array(coords[a]), np.array(coords[b])
        if kind == "frame":
            mid = 0.5 * (xa + xb); rad = np.array([mid[0], mid[1], 0.0]); rad /= np.linalg.norm(rad)
            ax = (xb - xa) / np.linalg.norm(xb - xa)
            vec.append(rad - ax * (rad @ ax))
        else:
            vec.append(np.array([0, 0, 1.0]))
    ops.wipe()
    for e, (kind, nodes, *rest) in enumerate(elems):
        X = np.array([coords[n] for n in nodes])
        if kind == "shell":
            tk = tower.geometry((kcan[e] + 0.5) * H / N_CAN)[1] * thin
            Ke = micro(X, "shell", sec_t=tk)
        else:
            bi = e - ne
            Ke = micro(X, kind, vecxz=vec[bi], prop=props[kind])
        dofs = np.concatenate([6 * (n - 1) + np.arange(6) for n in nodes])
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(Ke.ravel())
    ops.wipe()
    ndof = 6 * full["n_nodes"]
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)).tocsr()
    K = 0.5 * (K + K.T)
    fixed = np.concatenate([6 * b + np.arange(6) for b in m["base"]])
    return K, fixed, full


def geometric_stiffness(m, N, thin=1.0):
    import scipy.sparse as sp
    ei = elem_info(m)
    xyz = m["xyz"]
    rows, cols, vals = [], [], []
    gp = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / np.sqrt(3)
    for e, c in enumerate(ei["conns"]):
        X = xyz[c]
        x0 = X.mean(0)
        loc = np.c_[(X - x0) @ ei["e1"][e], (X - x0) @ ei["e2"][e]]
        S = np.array([[N[e, 0], N[e, 2]], [N[e, 2], N[e, 1]]])
        if len(c) == 4:
            Kc = np.zeros((4, 4))
            for xi, et in gp:
                dN = 0.25 * np.array([[-(1 - et), (1 - et), (1 + et), -(1 + et)],
                                      [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
                J = dN @ loc
                Gx = np.linalg.solve(J, dN)
                Kc += Gx.T @ S @ Gx * np.linalg.det(J)
        else:
            A2 = np.array([[1, *loc[0]], [1, *loc[1]], [1, *loc[2]]])
            Ci = np.linalg.inv(A2)
            Gx = Ci[1:, :]
            Kc = Gx.T @ S @ Gx * ei["area"][e]
        n = len(c)
        for a in range(n):
            for b in range(n):
                for d in range(3):
                    rows.append(6 * c[a] + d); cols.append(6 * c[b] + d); vals.append(Kc[a, b])
    return rows, cols, vals


def kg_matrix(m, N, ndof):
    import scipy.sparse as sp
    r, c, v = geometric_stiffness(m, N)
    Kg = sp.coo_matrix((v, (r, c)), shape=(ndof, ndof)).tocsr()
    return 0.5 * (Kg + Kg.T)


def membrane_forces_from_disp(m, U, thin=1.0):
    ei = elem_info(m)
    xyz = m["xyz"]
    C = E / (1 - NU ** 2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    out = np.zeros((len(ei["conns"]), 3))
    for e, c in enumerate(ei["conns"]):
        X = xyz[c]; x0 = X.mean(0)
        R = np.vstack([ei["e1"][e], ei["e2"][e]])
        loc = (X - x0) @ R.T
        u = U[c] @ R.T
        if len(c) == 4:
            dN = 0.25 * np.array([[-1, 1, 1, -1], [-1, -1, 1, 1]])
            J = dN @ loc
            Gx = np.linalg.solve(J, dN)
        else:
            A2 = np.c_[np.ones(3), loc]
            Gx = np.linalg.inv(A2)[1:, :]
        g = Gx @ u
        eps = np.array([g[0, 0], g[1, 1], g[0, 1] + g[1, 0]])
        out[e] = ei["t"][e] * thin * (C @ eps)
    return out


def static_ops(m, frame=True, load="storm", thin=1.0, system="UmfPack"):
    import openseespy.opensees as ops
    t0 = time.time()
    info = build_ops(m, frame=frame, thin=thin)
    L = storm_loads()
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    if load == "storm":
        apply_storm(ops, info, L["F"], L["M_top"])
    else:
        apply_gravity(ops, info, m, thin)
    ops.system(system); ops.numberer("RCM"); ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static")
    if ops.analyze(1) != 0:
        raise RuntimeError("static analysis failed")
    n = len(m["xyz"])
    U = np.array([ops.nodeDisp(i + 1) for i in range(n)])
    res = shell_stresses(ops, info)
    um = np.array(ops.nodeDisp(info["master"]))
    ops.wipe()
    return U, res, um, info, time.time() - t0
