from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

import fea2_model as fm

OUTD = fm.OUTD


def _load(fn):
    p = os.path.join(OUTD, fn)
    return json.load(open(p)) if os.path.exists(p) else None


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
    out["note"] = ("lam = load factor on the 50-yr storm hub force with gravity held constant; the storm alone "
                   "gives 0.40 f_y bending stress at the base, so lam = 2.5 is first yield in beam theory.")
    if "M1_framed" in out["lba"] and "M2_framed" in out["lba"]:
        out["mesh_check_lba_M1_vs_M2"] = out["lba"]["M1_framed"]["lam1"] / out["lba"]["M2_framed"]["lam1"] - 1
    json.dump(out, open(os.path.join(OUTD, "buckling_summary.json"), "w"), indent=1)
    print(json.dumps({k: {c: (v.get("lam1") or v.get("lam_peak")) for c, v in out[k].items()} for k in ("lba", "gmnia")}))
    return out


def summary():
    import fea2_weld_solid as ws
    out = dict(shell=_load("shell_summary.json"), buckling=buckling(),
               welds=ws.collect() if (_load("weld_girth.json") or _load("weld_door.json")) else None)
    json.dump(out, open(os.path.join(OUTD, "summary.json"), "w"), indent=1, default=float)
    print("summary.json written", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("buckling", "all"):
        buckling()
    if c in ("summary", "all"):
        summary()
