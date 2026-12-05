"""FEA2 summary and figures (full-tower shell, buckling, weld notch models).

  python fea2_report.py buckling   -> results/ideaA/fea2/buckling_summary.json
  python fea2_report.py figures    -> results/ideaA/fea2/figs/*.pdf (+ .png previews)
  python fea2_report.py summary    -> results/ideaA/fea2/summary.json (shell + buckling + welds)
  python fea2_report.py all

Every step uses only the files that exist, so it can be run while the jobs are still going.
Colour (banded jet, ANSYS style) only for the FE contour plots; line charts are greyscale.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "paper_ideaA", "scripts"))
import figstyle as fs  # noqa: E402  (fonts, sizes; sets the Agg backend)
import matplotlib.colors as mc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

import fea2_model as fm  # noqa: E402

OUTD = fm.OUTD
FIGD = os.path.join(OUTD, "figs")
os.makedirs(FIGD, exist_ok=True)
NB = 10


def _load(fn):
    p = os.path.join(OUTD, fn)
    return json.load(open(p)) if os.path.exists(p) else None


def _save(fig, name):
    fig.savefig(os.path.join(FIGD, name + ".pdf"))
    fig.savefig(os.path.join(FIGD, name + ".png"), dpi=200)
    plt.close(fig)
    print("figure", name, flush=True)


def banded(vmin, vmax, n=NB):
    b = np.linspace(vmin, vmax, n + 1)
    cmap = plt.get_cmap("jet", n)
    return b, cmap, mc.BoundaryNorm(b, n)


def colourbar(fig, ax, b, cmap, label, fmt="{:.2f}"):
    norm = mc.BoundaryNorm(b, cmap.N)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal",
                      fraction=0.05, pad=0.2, ticks=b[::2])
    cb.ax.set_xticklabels([fmt.format(v) for v in b[::2]])
    cb.ax.tick_params(labelsize=7, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label(label, fontsize=7.5, labelpad=2)
    return cb


# ---------------------------------------------------------------- buckling summary
def buckling():
    out = dict(lba={}, gmnia={})
    for fn in sorted(glob.glob(os.path.join(OUTD, "lba_*.json"))):
        d = json.load(open(fn))
        out["lba"][d["case"]] = dict(lam1=d["lam"][0], lam=d["lam"][:3], lam_proportional=d["lam_proportional"][:1],
                                     mode_peak=d["mode_peak"][0], n_shells=d["n_shells"],
                                     sigma_cr_MPa=d["sigma_cr_far_from_door_MPa"],
                                     ratio_to_classical=d["ratio_to_classical"])
    for fn in sorted(glob.glob(os.path.join(OUTD, "gmnia_*.json"))):
        d = json.load(open(fn))
        key = d["case"]
        base = key.replace("_perfect", "").replace("_neg", "")
        lam_lba = out["lba"].get(base, {}).get("lam1")
        out["gmnia"][key] = dict(lam_peak=d["lam_peak"], ux_peak_m=d["ux_peak"], status=d["status"], steps=d["steps"],
                                 peak_passed=d.get("peak_passed", False), lower_bound=not d.get("peak_passed", False),
                                 imperfection=d["imperfection"], lam_LBA=lam_lba,
                                 knockdown=(d["lam_peak"] / lam_lba) if lam_lba else None)
    # storm reference: the 50-yr storm gives 0.40 f_y at the base (fea2_model.storm_loads)
    out["note"] = ("lam = load factor on the 50-yr storm hub force with gravity held constant; the storm alone "
                   "gives 0.40 f_y bending stress at the base, so lam = 2.5 is first yield in beam theory.")
    if "M1_framed" in out["lba"] and "M2_framed" in out["lba"]:
        out["mesh_check_lba_M1_vs_M2"] = out["lba"]["M1_framed"]["lam1"] / out["lba"]["M2_framed"]["lam1"] - 1
    json.dump(out, open(os.path.join(OUTD, "buckling_summary.json"), "w"), indent=1)
    print(json.dumps({k: {c: (v.get("lam1") or v.get("lam_peak")) for c, v in out[k].items()} for k in ("lba", "gmnia")}))
    return out


# ---------------------------------------------------------------- figures
def developed(m, region):
    """Shell element polygons in developed coordinates (s = R(z) * angle from the door, z)."""
    ei = fm.elem_info(m)
    xyz = m["xyz"]
    th = fm.wrap(np.arctan2(xyz[:, 1], xyz[:, 0]) - fm.TH_DOOR)
    s = th * fm.R_mid(xyz[:, 2])
    polys, keep = [], []
    for e, c in enumerate(ei["conns"]):
        zc = xyz[c, 2].mean(); sc = s[c].mean()
        if region(sc, zc) and np.ptp(s[c]) < 1.0:          # skip the seam at +-pi R
            polys.append(np.c_[s[c], xyz[c, 2]]); keep.append(e)
    return polys, np.array(keep), ei


def fig_door_stress(name="M1"):
    m = fm.make_mesh(name)
    for key in ("framed", "unframed"):
        fn = os.path.join(OUTD, f"static_{name}_{key}.npz")
        if not os.path.exists(fn):
            continue
        res = np.load(fn)["res"]
        polys, keep, ei = developed(m, lambda s, z: abs(s) < 2.0 and z < 5.6)
        S = fm.surface_stress(res, ei["t"])
        F = fm.storm_loads()["F"]
        nom = abs(fm.nominal_stress(2.2, fm.TH_DOOR, F))
        v = np.max(np.abs(S["s11"][keep]), axis=1) / nom                # |vertical stress|, worse face
        b, cmap, norm = banded(0.0, 2.5 if key == "framed" else 4.0)
        fig, ax = plt.subplots(figsize=(fs.HALF, 3.0))
        pc = PolyCollection(polys, array=v, cmap=cmap, norm=norm, edgecolors="k", linewidths=0.05)
        ax.add_collection(pc)
        ax.set_xlim(-2.0, 2.0); ax.set_ylim(0, 5.6); ax.set_aspect("equal")
        ax.set_xlabel("arc length from door centre [m]"); ax.set_ylabel("height [m]")
        i = int(np.argmax(v))
        ax.text(0.02, 0.98, f"Max {v.max():.2f}", transform=ax.transAxes, fontsize=7, va="top",
                family="monospace", bbox=dict(fc="w", ec="none", pad=1))
        colourbar(fig, ax, b, cmap, r"$|\sigma_z|/\sigma_{nom}$ (shell, " + key + " door)")
        fig.tight_layout()
        _save(fig, f"fea2_door_stress_{name}_{key}")


def fig_lba_mode(case="M1_framed"):
    fn = os.path.join(OUTD, f"lba_modes_{case}.npy")
    if not os.path.exists(fn):
        return
    name = case.split("_")[0]
    m = fm.make_mesh(name)
    mode = np.load(fn)[0]
    xyz = m["xyz"]
    rad = np.c_[xyz[:, 0], xyz[:, 1]] / np.hypot(xyz[:, 0], xyz[:, 1])[:, None]
    ur = mode[:, 0] * rad[:, 0] + mode[:, 1] * rad[:, 1]
    polys, keep, ei = developed(m, lambda s, z: z < 36.0)
    v = np.array([ur[c].mean() for c in np.array(ei["conns"], dtype=object)[keep]])
    b, cmap, norm = banded(-1.0, 1.0)
    fig, ax = plt.subplots(figsize=(fs.HALF, 3.4))
    ax.add_collection(PolyCollection(polys, array=v, cmap=cmap, norm=norm, edgecolors="none"))
    ax.set_xlim(-np.pi * 3.0, np.pi * 3.0); ax.set_ylim(0, 36); ax.set_aspect("auto")
    ax.set_xlabel("arc length from door centre [m]"); ax.set_ylabel("height [m]")
    lb = _load(f"lba_{case}.json")
    if lb:
        ax.text(0.02, 0.98, rf"$\lambda_1$ = {lb['lam'][0]:.2f}", transform=ax.transAxes, fontsize=7, va="top",
                family="monospace", bbox=dict(fc="w", ec="none", pad=1))
    colourbar(fig, ax, b, cmap, "radial displacement, LBA mode 1 (normalized)", "{:.1f}")
    fig.tight_layout()
    _save(fig, f"fea2_lba_mode_{case}")


def fig_gmnia():
    fns = sorted(f for f in glob.glob(os.path.join(OUTD, "gmnia_*.json")) if "_run" not in f)
    if not fns:
        return
    sty = {"framed": ("0.0", "-"), "unframed": ("0.4", "--"), "thin": ("0.6", "-.")}
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.2))
    for fn in fns:
        d = json.load(open(fn))
        c = np.array(d["curve"])
        k = "thin" if "thin" in d["case"] else ("unframed" if "unframed" in d["case"] else "framed")
        col, ls = sty[k]
        lab = {"framed": "framed door", "unframed": "unframed door", "thin": "framed, 10 % thinner"}[k]
        ax.plot(-c[:, 1], c[:, 0], color=col, ls=ls, label=lab)
        ax.plot(-d["ux_peak"], d["lam_peak"], "o", color=col, ms=3,
                mfc=col if d.get("peak_passed") else "white")             # open: not converged past the peak
    ax.axhline(1.0, color="0.5", lw=0.6, ls=":")
    ax.text(0.04, 0.97, "50-yr storm", fontsize=7, va="top", ha="left", color="0.3")
    ax.axhline(1.35 * 1.1, color="0.3", lw=0.6, ls="--")
    ax.text(0.04, 1.35 * 1.1 - 0.03, r"design need $\gamma_F\gamma_{M1}$ = 1.49", fontsize=7, va="top", ha="left", color="0.3")
    ax.text(0.98, 0.03, "open marker: run stopped\nbefore the peak (lower bound)", fontsize=6, ha="right",
            va="bottom", color="0.3", transform=ax.transAxes)
    ax.set_xlabel("tower-top displacement [m]"); ax.set_ylabel(r"storm load factor $\lambda$")
    ax.set_xlim(0, 2.2); ax.set_ylim(0, 2.4)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    _save(fig, "fea2_gmnia_curves")


def fig_door_scan():
    D = _load("weld_door.json")
    if not D:
        return
    rows = D["global_"]["scan"]
    s = np.array([r["s"] for r in rows]) / 1e3
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.0))
    ax.plot(s, [r["hs_p1"] for r in rows], "k-", label="max. principal")
    ax.plot(s, [r["hs_par"] for r in rows], color="0.45", ls="--", label="parallel to weld")
    ax.plot(s, [r["hs_perp"] for r in rows], color="0.6", ls="-.", label="normal to weld")
    hh, rc, hw = D["geometry"]["hh"], D["geometry"]["rc"], D["geometry"]["hw"]
    ax.set_ylim(-0.5, 3.2)
    for x in ((hh - rc) / 1e3, (hh - rc + 0.5 * np.pi * rc) / 1e3):
        ax.axvline(x, color="0.7", lw=0.5)
    ax.text((hh - rc) / 2e3, ax.get_ylim()[1] * 0.98, "side", ha="center", va="top", fontsize=7)
    ax.text((hh - rc + 0.25 * np.pi * rc) / 1e3, ax.get_ylim()[1] * 0.98, "corner", ha="center", va="top", fontsize=7)
    ax.set_xlabel("edge position from mid-height [m]")
    ax.set_ylabel(r"$\sigma_{hs}/\sigma_{nom}$ at weld toe")
    ax.legend(loc="upper left", fontsize=6.5, frameon=False, bbox_to_anchor=(0.0, 0.88))
    fig.tight_layout()
    _save(fig, "fea2_door_hotspot_scan")


def fig_notch(fn_npz, name, title, window):
    """Max principal stress in the mid cross-section of a notch submodel (P2 nodes near the plane)."""
    p = os.path.join(OUTD, fn_npz)
    if not os.path.exists(p):
        return
    d = np.load(p)
    X, S = d["xs"], d["S"]
    import fea2_weld_solid as ws
    if "door" in fn_npz:
        return fig_notch_grid(d, name, title, window)
    y_axis = 1 if "door" in fn_npz else 2          # extrusion direction of the slice
    yv = X[y_axis]
    ymid = 0.0 if y_axis == 1 else 0.5 * (yv.min() + yv.max())
    sel = np.abs(yv - ymid) < max(0.3, np.ptp(yv) * 0.02)
    ax_a, ax_b = (0, 2) if y_axis == 1 else (0, 1)
    s1 = ws.principal_max(S[:, sel])
    from matplotlib.tri import Triangulation
    tri = Triangulation(X[ax_a, sel], X[ax_b, sel])
    xa, xb = X[ax_a, sel], X[ax_b, sel]
    x0, x1, y0, y1 = window
    # mask triangles that bridge air (longer than 3 local sizes)
    T = tri.triangles
    L = np.max([np.hypot(xa[T[:, i]] - xa[T[:, j]], xb[T[:, i]] - xb[T[:, j]]) for i, j in ((0, 1), (1, 2), (0, 2))], 0)
    tri.set_mask(L > 3.0 * np.percentile(L, 60))
    vmax = float(s1.max())
    b, cmap, norm = banded(min(0.0, float(s1.min())), vmax)
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.6))
    ax.tripcolor(tri, s1, cmap=cmap, norm=norm, shading="gouraud")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    ax.text(0.02, 0.98, f"Max {s1.max():.2f}", transform=ax.transAxes, fontsize=7, va="top",
            family="monospace", bbox=dict(fc="w", ec="none", pad=1))
    colourbar(fig, ax, b, cmap, title)
    fig.tight_layout()
    _save(fig, name)


def fig_notch_grid(d, name, title, window, h=0.08):
    """Door slice: max principal stress on the mid plane (local Y = 0), sampled on a regular grid.
    Values: linear interpolation of the P2 nodal stresses; points outside the solid are masked."""
    from scipy.interpolate import LinearNDInterpolator
    import fea2_weld_solid as ws
    X, S = d["xs"], d["S"]
    x0, x1, y0, y1 = window
    gx, gz = np.meshgrid(np.arange(x0, x1 + h, h), np.arange(y0, y1 + h, h))
    P = np.vstack([gx.ravel(), np.zeros(gx.size), gz.ravel()])
    # solid region = closed (n, w) profile of the slice (arcs discretised)
    from matplotlib.path import Path
    segs, _ = ws.door_profile(ws.door_t(), n_max=60.0, w_max=60.0)
    pts = []
    for sg in segs:
        if sg[0] == "L":
            pts += [sg[1], sg[2]]
        else:
            a, c, b = sg[1], sg[2], sg[3]
            r = np.hypot(*(a - c))
            t0, t1 = np.arctan2(*(a - c)[::-1]), np.arctan2(*(b - c)[::-1])
            dt = (t1 - t0 + np.pi) % (2 * np.pi) - np.pi          # short way round (fillets < 180 deg)
            tt = t0 + dt * np.linspace(0, 1, 25)
            pts += list(np.c_[c[0] + r * np.cos(tt), c[1] + r * np.sin(tt)])
    inside = Path(np.array(pts)).contains_points(np.c_[P[0], P[2]], radius=-1e-9)
    band = np.abs(X[1]) < 2.5                       # nodes near the mid plane; stress ~uniform along Y here
    s1n = ws.principal_max(S[:, band])
    f = LinearNDInterpolator(np.c_[X[0, band], X[2, band]], s1n)
    v = np.full(gx.size, np.nan)
    v[inside] = f(P[0, inside], P[2, inside])
    v = v.reshape(gx.shape)
    W = _load("weld_door.json")
    sv = int(name.split("_s")[-1])
    key = "at_max" if sv > 100 else "side_mid"
    kw = W["notch"][key]["plate_toe"]["sigma1"] if W and "notch" in W else np.nanmax(v)
    b, cmap, norm = banded(0.0, 6.0)                 # common scale for both door slices
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.6))
    ax.pcolormesh(gx, gz, np.ma.masked_invalid(v), cmap=cmap, norm=norm, shading="auto", rasterized=True)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_xlabel("n [mm] (bar < 0 < wall)"); ax.set_ylabel("w [mm]")
    ax.text(0.98, 0.98, f"$K_w$ = {kw:.2f}", transform=ax.transAxes, fontsize=7, va="top", ha="right",
            family="monospace", bbox=dict(fc="w", ec="none", pad=1))
    colourbar(fig, ax, b, cmap, title)
    fig.tight_layout()
    _save(fig, name)


def figures():
    fig_door_stress("M1")
    fig_lba_mode("M1_framed")
    fig_gmnia()
    fig_door_scan()
    fig_notch("girth_e0.1_b_sol.npz", "fea2_notch_girth", r"$\sigma_1/\sigma_{nom}$, girth weld, e = 0.1t",
              (-30, 30, -35, 25))
    for f in sorted(glob.glob(os.path.join(OUTD, "door_sub_s*_sol.npz"))):
        b = os.path.basename(f).replace("_sol.npz", "")
        fig_notch(os.path.basename(f), "fea2_notch_" + b, r"$\sigma_1/\sigma_{nom}$, door frame weld",
                  (-10, 30, 5, 40))


# ---------------------------------------------------------------- summary
def summary():
    import fea2_weld_solid as ws
    out = dict(shell=_load("shell_summary.json"), buckling=buckling(),
               welds=ws.collect() if (_load("weld_girth.json") or _load("weld_door.json")) else None)
    out["figures"] = sorted(os.path.basename(f) for f in glob.glob(os.path.join(FIGD, "*.pdf")))
    json.dump(out, open(os.path.join(OUTD, "summary.json"), "w"), indent=1, default=float)
    print("summary.json written", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("buckling", "all"):
        buckling()
    if c in ("figures", "all"):
        figures()
    if c in ("summary", "all"):
        summary()
