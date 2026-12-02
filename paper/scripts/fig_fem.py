"""ANSYS-style colour contour panels of the tower model and results (one PDF per panel).

  python fig_fem.py      -> figures/panels/fem_*.pdf

Each panel draws the tapered tower as a shaded cylinder (diameter exaggerated), coloured with a
banded rainbow scale, with the undeformed outline where a deformation is shown and a Max/Min
box in the style of commercial finite element post-processors.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))
sys.path.insert(0, ROOT)

import figstyle as fs  # noqa: E402


def _save_fixed(fig, name):
    fig.savefig(os.path.join(fs.PANELS, name + ".pdf"))
    plt.close(fig)


fs.save = _save_fixed
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mc  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import tower  # noqa: E402
import rbi2  # noqa: E402
from problem import OUT, Instance  # noqa: E402

N = json.load(open(os.path.join(PAPER, "data", "numbers.json")))
W_P, H_P = 1.32, 2.3          # panel size [in] at print scale (4 panels across 5.4 in)
RS = 2.6                       # diameter exaggeration
NB = 10                        # colour bands
H = tower.H_TOWER


def banded(vmin, vmax, log=False, n=NB):
    if log:
        b = np.geomspace(vmin, vmax, n + 1)
    else:
        b = np.linspace(vmin, vmax, n + 1)
    cmap = plt.get_cmap("jet", n)
    return b, cmap, mc.BoundaryNorm(b, n)


def draw(ax, zgrid, vals, bounds, cmap, norm, shift=None, outline=False, doors=True, rings=False, across=False):
    """rings: values exist only at the detail heights zgrid (drawn as coloured bands on a grey
    tower); across: value = vals * (x / R), the bending stress over the projected section."""
    zz = np.linspace(0, H, 900)
    D, _ = tower.geometry(zz)
    R = RS * D / 2
    xs = np.zeros_like(zz) if shift is None else np.interp(zz, zgrid, shift)
    if rings:
        v = np.asarray(vals)[np.argmin(np.abs(zz[:, None] - np.asarray(zgrid)[None, :]), axis=1)]
    else:
        v = np.interp(zz, zgrid, vals)
    xx = np.linspace(-21, 21, 500)
    u = (xx[None, :] - xs[:, None]) / R[:, None]
    inside = np.abs(u) <= 1
    light = 0.55 + 0.45 * np.sqrt(np.clip(1 - (u - 0.3) ** 2 / 1.7, 0, 1))
    if across:
        rgb2 = cmap(norm(v[:, None] * np.clip(u, -1, 1)))[..., :3]
    else:
        rgb2 = np.broadcast_to(cmap(norm(v))[:, None, :3], (len(zz), len(xx), 3)).copy()
    if rings:
        near = np.min(np.abs(zz[:, None] - np.asarray(zgrid)[None, :]), axis=1) <= 0.75
        rgb2[~near] = 0.86
    img = np.ones((len(zz), len(xx), 4))
    img[..., :3] = rgb2 * light[..., None]
    img[..., 3] = inside
    if doors:
        door = (zz[:, None] > 0.6) & (zz[:, None] < 3.8) & (np.abs(xx[None, :] - xs[:, None]) < 0.8 * RS) & inside
        img[door, :3] = 0.15
    if outline:
        ax.plot(RS * tower.geometry(zz)[0] / 2, zz, color="0.3", lw=0.6, ls=(0, (3, 2)), zorder=4)
        ax.plot(-RS * tower.geometry(zz)[0] / 2, zz, color="0.3", lw=0.6, ls=(0, (3, 2)), zorder=4)
    ax.imshow(img, origin="lower", extent=[xx[0], xx[-1], 0, H], aspect="auto", interpolation="bilinear", zorder=2)
    ax.plot(xs + R, zz, color="k", lw=0.45, zorder=3)
    ax.plot(xs - R, zz, color="k", lw=0.45, zorder=3)
    ax.set_xlim(xx[0], xx[-1]); ax.set_ylim(-2, H + 2)
    ax.set_xticks([]); ax.set_yticks([0, 20, 40, 60, 80])
    ax.tick_params(labelsize=7, length=2)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)


def _f(fmt, x):
    if "e" in fmt:
        return r"$10^{%d}$" % int(np.round(np.log10(x)))
    return fmt.format(x)


def legend(fig, bounds, cmap, label, fmt="{:.2g}", log=False):
    cax = fig.add_axes([0.17, 0.155, 0.70, 0.032])
    norm = mc.BoundaryNorm(bounds, cmap.N)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=[bounds[0], bounds[len(bounds) // 2], bounds[-1]])
    cb.ax.set_xticklabels([_f(fmt, bounds[0]), _f(fmt, bounds[len(bounds) // 2]), _f(fmt, bounds[-1])])
    cb.ax.tick_params(labelsize=6.5, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    fig.text(0.52, 0.015, label, fontsize=7, ha="center", va="bottom")


def maxmin(ax, vmax, vmin, fmt):
    if "e" in fmt:
        e = lambda x: r"$%.1f\times10^{%d}$" % (x / 10 ** np.floor(np.log10(x)), np.floor(np.log10(x)))
        smin = r"$<10^{-6}$" if vmin < 1e-6 else e(vmin)
        txt = "Max " + e(vmax) + "  Min " + smin
    else:
        txt = "Max " + fmt.format(vmax) + "  Min " + fmt.format(vmin)
    ax.figure.text(0.52, 0.245, txt, fontsize=6.3, ha="center", va="center", family="monospace")


def panel(name, zgrid, vals, bounds, cmap, norm, label, fmt="{:.2g}", shift=None, outline=False, log=False,
          vrange=None, rings=False, across=False):
    fig = plt.figure(figsize=(W_P, H_P))
    ax = fig.add_axes([0.26, 0.31, 0.70, 0.67])
    draw(ax, zgrid, vals, bounds, cmap, norm, shift=shift, outline=outline, rings=rings, across=across)
    lo, hi = vrange if vrange else (np.min(vals), np.max(vals))
    maxmin(ax, hi, lo, fmt)
    ax.set_ylabel("height [m]", fontsize=7.5, labelpad=1)
    legend(fig, bounds, cmap, label, fmt, log)
    fs.save(fig, name)


def per_height(z, v, agg=np.max):
    zu = np.unique(z)
    return zu, np.array([agg(v[z == q]) for q in zu])


def main():
    md = tower.modal()
    zn = md["z"]
    dets = tower.details()
    zd = np.array([d["z"] for d in dets])
    # (a) mesh: wall thickness
    t = tower.geometry(zn)[1] * 1e3
    b, cm, nm = banded(24.0, 36.0)
    fig = plt.figure(figsize=(W_P, H_P))
    ax = fig.add_axes([0.26, 0.31, 0.70, 0.67])
    draw(ax, zn, t, b, cm, nm)
    for z in zn:
        r = RS * tower.geometry(z)[0] / 2
        ax.plot([-r, r], [z, z], color="k", lw=0.25, zorder=4)
    for zf in (29.2, 58.4):
        r = RS * tower.geometry(zf)[0] / 2
        ax.plot([-r - 1.5, r + 1.5], [zf, zf], color="k", lw=1.2, zorder=4)
    maxmin(ax, t.max(), t.min(), "{:.1f}")
    ax.set_ylabel("height [m]", fontsize=7.5, labelpad=1)
    legend(fig, b, cm, "wall thickness [mm]", "{:.0f}")
    fs.save(fig, "fem_a_mesh")
    # (b, c) mode shapes
    for k, nm_ in ((0, "fem_b_mode1"), (1, "fem_c_mode2")):
        phi = md["phi"][k] / np.abs(md["phi"][k]).max()
        phi = phi * np.sign(phi[np.argmax(np.abs(phi))])          # largest deflection to the right
        a = np.abs(phi)
        b, cm, nmz = banded(0.0, 1.0)
        panel(nm_, zn, a, b, cm, nmz, f"mode {k + 1}, {md['omega'][k] / 2 / np.pi:.2f} Hz, |u|", "{:.2f}",
              shift=7.0 * phi, outline=True)
    # (d) static bending stress at rated thrust
    T = tower.thrust(11.4)
    M = T * (tower.H_HUB - zn)
    sig = M / tower.section(zn)[2] / 1e6
    sm = np.ceil(sig.max() / 5) * 5
    b, cm, nmz = banded(-sm, sm)
    panel("fem_d_stress", zn, sig, b, cm, nmz, r"$\sigma_{zz}$, rated thrust [MPa]", "{:.0f}", across=True,
          vrange=(-sig.max(), sig.max()))
    # (e) equivalent stress range and (f-h) utilization per site
    sites = {"A": ("tables_A_20.pkl", 20), "W": ("tables_W_20.pkl", 20), "B": ("tables_B_25.pkl", 25)}
    D = {}
    for s, (fn, tp) in sites.items():
        S = pickle.load(open(os.path.join(OUT, fn), "rb"))
        D[s] = S["dvec"] * tp
    FAT = np.array([d["FAT"] for d in dets])
    dsig = FAT * D["A"] ** (1 / 3)
    zu, du = per_height(zd, dsig)
    b, cm, nmz = banded(0.0, np.ceil(du.max() / 10) * 10)
    panel("fem_e_dsig", zu, du, b, cm, nmz, r"$\Delta\sigma_{eq}$, 20 yr [MPa]", "{:.0f}", rings=True)
    b, cm, nmz = banded(0.0, 0.9)
    for s, nm_ in (("A", "fem_f_DA"), ("W", "fem_g_DW"), ("B", "fem_h_DB")):
        zu, du = per_height(zd, D[s])
        panel(nm_, zu, du, b, cm, nmz, f"fatigue utilization, site {s}", "{:.2f}", rings=True)
    # (i) critical crack depth under the median storm, K_mat 100
    P = dict(rbi2.PAR2)
    shape = rbi2.uls_shape(dets)
    sig50 = P["sig50_frac"] * P["f_y"]
    acr = []
    for i, d in enumerate(dets):
        sg = np.array([d["SCF"] * sig50 * shape[i] * 1.0])
        ac = P["ac_frac"] * d["t_mm"]
        acr.append(float(rbi2.a_crit(sg, P["sig_res_aw"], d["t_mm"], ac, P)[0]))
    acr = np.array(acr)
    zu, au = per_height(zd, acr, np.min)
    b, cm, nmz = banded(0.0, 18.0)
    cmr = plt.get_cmap("jet_r", NB)
    panel("fem_i_acr", zu, au, b, cmr, nmz, r"$a_{cr}$, 50-yr storm [mm]", "{:.1f}", rings=True)
    # (j, k) detail failure probability without action and after the 1 % plan
    I = Instance("A24u")
    p0 = I.s1[:, 0]
    a1 = np.array(N["single"]["A24u"]["plan1"]["A"])
    p1 = I.s1[np.arange(I.nd), a1]
    b, cm, nmz = banded(1e-6, 1e-1, log=True)
    zg = np.linspace(0, H, 400)
    for v, nm_, lab in ((p0, "fem_j_p0", r"$P_f$ per detail, no action"), (p1, "fem_k_p1", r"$P_f$ per detail, 1 % plan")):
        zu, vu = per_height(zd, v)
        panel(nm_, zu, np.maximum(vu, 1e-9), b, cm, nmz, lab, "{:.0e}", log=True, vrange=(v.min(), v.max()),
              rings=True)
    # (l) the plan itself, categorical
    cols, names = fs.ACT_COL, fs.ACT_NAME
    fig = plt.figure(figsize=(W_P, H_P))
    ax = fig.add_axes([0.26, 0.31, 0.70, 0.67])
    zu = np.unique(zd)
    act = np.array([int(np.max(a1[zd == q] % 6)) for q in zu])
    cmap = mc.ListedColormap([cols[k] for k in range(6)])
    nmz = mc.BoundaryNorm(np.arange(-0.5, 6.5), 6)
    draw(ax, zu, act.astype(float), None, cmap, nmz, rings=True)
    for q in zu:
        if (a1[zd == q] >= 6).any():
            r = RS * tower.geometry(q)[0] / 2
            ax.plot([r + 1.2, r + 4.2], [q, q], color="k", lw=1.0, solid_capstyle="butt", zorder=5)
    ax.set_ylabel("height [m]", fontsize=7.5, labelpad=1)
    used = sorted({int(x % 6) for x in a1})
    hs = [Patch(facecolor=cols[k], edgecolor="k", lw=0.3, label=names[k]) for k in used]
    hs.append(plt.Line2D([], [], color="k", lw=1.0, label="re-inspected"))
    fig.legend(handles=hs, loc="lower center", fontsize=6.3, ncol=2, frameon=False, bbox_to_anchor=(0.52, 0.0),
               handlelength=0.9, columnspacing=0.4, handletextpad=0.25)
    fs.save(fig, "fem_l_plan")
    print("done")


if __name__ == "__main__":
    main()
