"""Tower fatigue from the OpenFAST runs and comparison with the spectral model of tower.py.

For every run: bending moments (side-to-side Mx, fore-aft My) at the base, 9 ElastoDyn gauges
and the yaw bearing are interpolated linearly to the 24 detail heights; the stress at 36 points
round the circumference is SCF (My cos b + Mx sin b) / W(z); rainflow counting gives
sum(dsigma^3) per 600 s.  Annual omega (MPa^3, same definition as tower.annual_omega) follows from
the Weibull distribution of the site (2 m/s bins 3-25 m/s), 97 % availability and the 12-sector
wind rose (fixed-azimuth details at their azimuth, others at the worst point).

  python analyze_aero.py            -> results/ideaA/aero/aero_summary.json
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numba
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))
import tower  # noqa: E402

RUNS = os.path.join(ROOT, "results", "ideaA", "aero", "runs")
OUTF = os.path.join(ROOT, "results", "ideaA", "aero", "aero_summary.json")
H = tower.H_TOWER
Z_G = np.r_[0.0, [(n - 0.5) * H / 20 for n in (2, 4, 6, 8, 10, 12, 14, 16, 18)], H]
BETA = np.deg2rad(np.arange(36) * 10.0)
U_BINS = np.arange(4.0, 24.01, 2.0)
SITE_OF = {"I16": "A", "I14": "B", "I18": "W", "wake": "A"}


@numba.njit(cache=True)
def rf_sum3(x):
    """Sum of cubed ranges by 4-point rainflow (half cycles of the residue counted as 0.5)."""
    n = x.size
    tp = np.empty(n)
    m = 0
    tp[0] = x[0]; m = 1
    for i in range(1, n - 1):
        if (x[i] - x[i - 1]) * (x[i + 1] - x[i]) < 0:
            tp[m] = x[i]; m += 1
    tp[m] = x[n - 1]; m += 1
    st = np.empty(m)
    k = 0
    s3 = 0.0
    for i in range(m):
        st[k] = tp[i]; k += 1
        while k >= 4:
            r1 = abs(st[k - 3] - st[k - 4]); r2 = abs(st[k - 2] - st[k - 3]); r3 = abs(st[k - 1] - st[k - 2])
            if r2 <= r1 and r2 <= r3:
                s3 += r2 ** 3
                st[k - 3] = st[k - 1]
                k -= 2
            else:
                break
    for i in range(k - 1):
        s3 += 0.5 * abs(st[i + 1] - st[i]) ** 3
    return s3


def run_sum3(fn, dets):
    d = np.load(fn)
    Mx = np.vstack([d["TwrBsMxt"]] + [d[f"TwHt{k}MLxt"] for k in range(1, 10)] + [d["YawBrMxp"]]).astype(float)
    My = np.vstack([d["TwrBsMyt"]] + [d[f"TwHt{k}MLyt"] for k in range(1, 10)] + [d["YawBrMyp"]]).astype(float)
    z = np.array([q["z"] for q in dets])
    W = tower.section(z)[2]
    out = np.zeros((len(dets), len(BETA)))
    for i, q in enumerate(dets):
        mx = np.array([np.interp(q["z"], Z_G, Mx[:, t]) for t in range(0)]) if False else None
        j = np.searchsorted(Z_G, q["z"]) - 1
        j = min(max(j, 0), len(Z_G) - 2)
        w = (q["z"] - Z_G[j]) / (Z_G[j + 1] - Z_G[j])
        mx = (1 - w) * Mx[j] + w * Mx[j + 1]
        my = (1 - w) * My[j] + w * My[j + 1]
        for b, be in enumerate(BETA):
            sig = q["SCF"] * (my * np.cos(be) + mx * np.sin(be)) / W[i] / 1e3     # kN m -> MPa
            out[i, b] = rf_sum3(sig)
    return out


def main():
    dets = tower.details()
    res = {}
    for cls in SITE_OF:
        per_u = {}
        for u in U_BINS:
            fs = sorted(glob.glob(os.path.join(RUNS, f"{cls}_U{int(u):02d}_s*.npz")))
            if fs:
                per_u[int(u)] = np.mean([run_sum3(f, dets) for f in fs], axis=0)   # per 600 s, (nd, nbeta)
        if len(per_u) < len(U_BINS):
            print(cls, "incomplete", sorted(per_u)); continue
        S = tower.SITES[SITE_OF[cls]]
        cdf = lambda x: 1 - np.exp(-(x / S["A"]) ** S["k"])          # noqa: E731
        hours = 8766.0 * 0.97
        om_beta = sum((cdf(u + 1) - cdf(u - 1)) * hours * 6.0 * per_u[int(u)] for u in U_BINS)  # (nd, nbeta)
        th = np.deg2rad(np.arange(12) * 30.0)
        om = np.zeros(len(dets))
        for i, q in enumerate(dets):
            def at(a):                                                # absolute azimuth a [rad]
                bb = np.mod(a - th - np.pi, 2 * np.pi)                # relative to the downwind direction
                return np.sum(tower.ROSE * np.interp(bb, np.r_[BETA, 2 * np.pi], np.r_[om_beta[i], om_beta[i, 0]]))
            om[i] = at(np.deg2rad(q["ang"])) if q["ang"] is not None else max(at(a) for a in np.deg2rad(np.arange(0, 360, 5)))
        res[cls] = dict(omega=om.tolist(), per_u_base=[float(per_u[int(u)][0].max()) for u in U_BINS])
        print(cls, "done", flush=True)
    md = tower.modal()
    spec = {s: tower.annual_omega(s, md)[0].tolist() for s in ("A", "B", "W")}
    out = dict(dets=[dict(name=q["name"], z=q["z"], kind=q["kind"], FAT=q["FAT"]) for q in dets], aero=res,
               spectral=spec)
    json.dump(out, open(OUTF, "w"), indent=1)
    FAT = np.array([q["FAT"] for q in dets])
    for cls, r in res.items():
        s = SITE_OF[cls]
        rat = np.array(r["omega"]) / np.array(spec[s])
        print(f"{cls} site {s}: omega_OF/omega_spec median {np.median(rat):.2f} range {rat.min():.2f}-{rat.max():.2f};"
              f" door {rat[1]:.2f} base {rat[0]:.2f} top {rat[-1]:.2f}")


if __name__ == "__main__":
    main()
