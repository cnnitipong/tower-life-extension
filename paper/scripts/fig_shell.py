"""3D shell finite element results around the door opening (ANSYS-style contour panels).

  python fig_shell.py    -> figures/panels/shell_*.pdf, data/shell_scf.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mc  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

import shell_door as sd  # noqa: E402
import tower  # noqa: E402

MESH = dict(ds_edge=0.01, dz_fine=0.035)


def quads(door=True, **kw):
    z, th = sd.mesh(128, kw.get("dz_fine", 0.08), ds_edge=kw.get("ds_edge"))
    D, t = tower.geometry(z)
    R = (D - t) / 2
    nt = len(th)
    out = []
    for i in range(len(z) - 1):
        for j in range(nt):
            thc = sd._mid(th, j)
            dth = (thc - sd.THETA_DOOR + np.pi) % (2 * np.pi) - np.pi
            s = dth * 0.5 * (R[i] + R[i + 1])
            if door and sd.in_door(s, 0.5 * (z[i] + z[i + 1])):
                continue
            j2 = (j + 1) % nt
            pts = [(R[i], th[j], z[i]), (R[i], th[j2], z[i]), (R[i + 1], th[j2], z[i + 1]), (R[i + 1], th[j], z[i + 1])]
            out.append([(r * np.cos(a), r * np.sin(a), zz) for r, a, zz in pts])
    return np.array(out)


def ansys_legend(fig, rect, bounds, cmap, title, fmt="{:.2f}"):
    ax = fig.add_axes(rect)
    n = len(bounds) - 1
    for k in range(n):
        ax.add_patch(plt.Rectangle((0, k), 1, 1, fc=cmap(k), ec="k", lw=0.3))
        ax.text(1.25, k, fmt.format(bounds[k]), fontsize=6.3, va="center")
    ax.text(1.25, n, fmt.format(bounds[n]), fontsize=6.3, va="center")
    ax.set_xlim(0, 3.2); ax.set_ylim(-0.2, n + 0.2); ax.axis("off")
    ax.set_title(title, fontsize=7, loc="left", pad=2)


def render(name, door, frame, value, bounds, label, zoom, elev=8, azim=None, fmt="{:.2f}"):
    res, _ = sd.build(door=door, frame=frame, **MESH)
    Q = quads(door=door, **MESH)
    assert len(Q) == len(res), (len(Q), len(res))
    v = value(res)
    cmap = plt.get_cmap("jet", len(bounds) - 1)
    norm = mc.BoundaryNorm(bounds, len(bounds) - 1)
    fig = plt.figure(figsize=(fs.HALF, 2.8))
    ax = fig.add_axes([0.20, 0.0, 0.82, 1.0], projection="3d")
    cx, cy = np.cos(sd.THETA_DOOR), np.sin(sd.THETA_DOOR)
    if zoom:
        sel = np.array([(q[:, 2].mean() < 5.0) and ((q[:, 0].mean() * cx + q[:, 1].mean() * cy) > 1.6) for q in Q])
    else:
        sel = np.array([(q[:, 0].mean() * cx + q[:, 1].mean() * cy) > -0.5 for q in Q])
    pc = Poly3DCollection(Q[sel], facecolors=cmap(norm(np.clip(v[sel], bounds[0], bounds[-1] - 1e-9))),
                          edgecolors=(0, 0, 0, 0.12) if zoom else "none", linewidths=0.08)
    pc.set_rasterized(True)
    ax.add_collection3d(pc)
    P = Q[sel].reshape(-1, 3)
    ax.set_xlim(P[:, 0].min(), P[:, 0].max()); ax.set_ylim(P[:, 1].min(), P[:, 1].max()); ax.set_zlim(P[:, 2].min(), P[:, 2].max())
    ax.set_box_aspect((np.ptp(P[:, 0]), np.ptp(P[:, 1]), np.ptp(P[:, 2])), zoom=1.25 if zoom else 1.1)
    ax.view_init(elev=elev, azim=np.rad2deg(sd.THETA_DOOR) + (28 if azim is None else azim))
    ax.set_axis_off()
    ansys_legend(fig, [0.02, 0.18, 0.12, 0.64], bounds, cmap, label, fmt)
    fs.save(fig, name)
    return res


def main():
    ratio = lambda r: np.maximum(r[:, 4], r[:, 5]) * np.sign(r[:, 6]) / np.maximum(np.abs(r[:, 6]), 1.0)
    sig = lambda r: r[:, 4] / 1e6
    b_ratio = np.round(np.linspace(-0.25, 2.25, 11), 2)
    render("shell_a_global", True, True, sig, np.linspace(-80, 80, 11), r"$\sigma_{zz}$ [MPa]", zoom=False, elev=14,
           fmt="{:.0f}")
    render("shell_b_unframed", True, False, ratio, np.round(np.linspace(0.0, 3.0, 11), 2), r"$\sigma_{zz}/\sigma_{nom}$",
           zoom=True)
    render("shell_c_framed", True, True, ratio, np.round(np.linspace(0.0, 3.0, 11), 2), r"$\sigma_{zz}/\sigma_{nom}$",
           zoom=True)
    # hot-spot profile around the opening and mesh convergence
    J = json.load(open(os.path.join(ROOT, "results", "ideaA", "shell", "door_scf.json")))
    fig, ax = plt.subplots(figsize=(fs.HALF, 2.5))
    for key, ls, lab in (("unframed_ds0.006", "--", "no frame"), ("framed_ds0.01", "-", "flat-bar frame")):
        if key not in J:
            continue
        pr = np.array(J[key]["profile"])
        ax.plot(np.rad2deg(pr[:, 0]), pr[:, 1], color="k", ls=ls, lw=1.0, label=lab)
    ax.axhline(1.6, color="0.5", lw=0.8, ls=":", label="assumed, 1.6")
    ax.set_xlabel("position around the opening")
    ax.set_ylabel("hot-spot stress / nominal")
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xticklabels(["left\nside", "bottom", "right\nside", "top", "left\nside"], fontsize=7)
    ax.set_ylim(0, 3.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.3, frameon=False,
              handlelength=1.6, columnspacing=0.8)
    fs.clean(ax)
    fs.save(fig, "shell_d_profile")
    summ = {k: dict(hotspot_max=v.get("hotspot_max"), midside=v.get("hotspot", {}).get("1", {}).get("hs"),
                    n_el=v.get("n_el")) for k, v in J.items() if isinstance(v, dict)}
    json.dump(dict(check=J.get("check_membrane_over_nominal"), runs=summ),
              open(os.path.join(PAPER, "data", "shell_scf.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
