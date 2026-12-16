from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fea2_buckling as fb

PAT = re.compile(r"^(\S+) step (\d+) lam ([-\d.]+) ux ([-\d.]+) du ([\d.]+) it (\d+) t (\d+)")


def rebuild(log, name, frame, thin):
    rows = [PAT.match(s) for s in open(log, errors="ignore")]
    rows = [r for r in rows if r]
    case = rows[0].group(1)
    assert case == fb.tag(name, frame, thin), case
    lam = np.array([float(r.group(3)) for r in rows]); ux = np.array([float(r.group(4)) for r in rows])
    it = [int(r.group(6)) for r in rows]
    ux0 = ux[0] + float(rows[0].group(5))
    curve = [(0.0, float(ux0), 0)] + [(float(a), float(b), c) for a, b, c in zip(lam, ux, it)]
    lb = json.load(open(os.path.join(fb.OUTD, f"lba_{case}.json")))
    zc = lb["mode_peak"][0]["z"]
    amp, info = fb.imperfection_amplitude(zc, thin)
    info["amplitude"] = amp; info["z_peak"] = zc
    k0 = (lam[1] - lam[0]) / (ux[0] - ux[1]); k1 = (lam[-1] - lam[-2]) / (ux[-2] - ux[-1])
    i = int(np.argmax(lam))
    out = dict(case=case, lam_peak=float(lam[i]), ux_peak=float(ux[i]), steps=len(rows),
               status="stopped before the peak (solver slowdown); lower bound", peak_passed=False,
               lam_last=float(lam[-1]), tangent_stiffness_ratio_last=float(k1 / k0),
               curve=curve, imperfection=info, t_total=float(rows[-1].group(7)), source_log=os.path.basename(log))
    json.dump(out, open(os.path.join(fb.OUTD, f"gmnia_{case}.json"), "w"), indent=1)
    print(case, round(out["lam_peak"], 4), round(out["ux_peak"], 3), "k/k0", round(k1 / k0, 2))


if __name__ == "__main__":
    a = sys.argv[1:]
    for j in range(0, len(a), 4):
        rebuild(a[j], a[j + 1], a[j + 2] == "1", float(a[j + 3]))
