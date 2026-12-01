"""Export compact data for the interactive web tool (web/index.html).

For each case: detail list, option costs and downtime, access charges, the probability tables
p_i(a | U_k, G_l) on the quadrature nodes that hold 1 - 1e-6 of the posterior weight (stored as
uint16 log10 values, gzip + base64), the best-known front with its plans, and the farm plans.

  python build_data.py   -> web/data.js  (window.TOWER_DATA = {...})
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))
sys.path.insert(0, ROOT)

from problem import Instance  # noqa: E402
import rbi  # noqa: E402

CASES = {"A": ("A24u", "Site A, IEC I-A, 20 yr"), "W": ("W24u", "Site W, wake turbulence, 20 yr"),
         "B": ("B24u", "Site B, IEC II-B, 25 yr"), "L": ("A24L", "Site A, low toughness K = 50")}
FD = np.load(os.path.join(PAPER, "data", "fig_data.npz"), allow_pickle=True)


def pack(arr):
    return base64.b64encode(gzip.compress(arr.tobytes(), 9)).decode()


def case(inst):
    I = Instance(inst)
    p, w = I.tab["p"], I.tab["w"]
    o = np.argsort(-w)
    k = int(np.searchsorted(np.cumsum(w[o]), 1 - 1e-6)) + 1
    sel = o[:k]
    ws = w[sel] / w[sel].sum()
    P = p[:, :, sel]                                       # n x K x k
    L = np.log10(np.clip(P, 1e-15, 1.0))                   # [-15, 0]
    q = np.round((L + 15.0) / 15.0 * 65535).astype(np.uint16)
    # self check against the exact quadrature
    A = np.array([[0] * I.nd, [7] * I.nd, [11] * I.nd] + [list(np.random.default_rng(s).integers(0, I.K, I.nd))
                                                            for s in range(10)])
    Pd = 10 ** (q.astype(float) / 65535 * 15.0 - 15.0)
    ap = np.array([np.sum(ws * (1 - np.prod(1 - Pd[np.arange(I.nd), a], axis=0))) for a in A])
    ex = rbi.psys_exact(I.tab, A)
    err = float(np.max(np.abs(ap / ex - 1)))
    dets = [dict(name=d["name"], kind=d["kind"], z=round(d["z"], 2), sec=int(d["sec"]), SCF=d["SCF"], FAT=d["FAT"],
                 D=round(d["D"], 3)) for d in I.dets]
    yk = {key: {str(z): I.ycost[key][z] for z in I.ycost[key]} for key in I.ycost}
    yh = {key: {str(z): I.yh[key][z] for z in I.yh[key]} for key in I.yh}
    FB = FD[f"{inst}:FB"]; AB = FD[f"{inst}:AB"]
    return dict(inst=inst, nd=I.nd, K=I.K, nodes=int(k), check_max_rel_err=err,
                c=np.round(I.c, 4).tolist(), h=np.round(I.h, 3).tolist(), lp=I.lp,
                ycost=yk, yh=yh, p0=np.round(I.s1[:, 0], 8).tolist(), dets=dets,
                w=pack(ws.astype(np.float32)), p=pack(q), front=np.round(FB, 6).tolist(),
                front_plans=AB.tolist())


def main():
    out = {"cases": {}, "meta": {}}
    for key, (inst, label) in CASES.items():
        c = case(inst)
        c["label"] = label
        out["cases"][key] = c
        print(key, inst, "nodes", c["nodes"], "max rel err", round(c["check_max_rel_err"], 6), flush=True)
    fp = json.load(open(os.path.join(PAPER, "data", "farm_plans.json")))
    out["farm"] = {f: dict(pos=v["pos"], mult=v["mult"], low=v["low"], z=v["z"],
                           plans={k: dict(EN=p["EN"], cost=p["cost"], A=p["A"], P=p["P"]) for k, p in v["plans"].items()})
                   for f, v in fp.items()}
    N = json.load(open(os.path.join(PAPER, "data", "numbers.json")))
    out["meta"]["paper"] = dict(reinsp=[N["single"][i]["reinsp_saving"]["median"] for i in ("A24u", "W24u", "B24u", "A24L")])
    s = "window.TOWER_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n"
    open(os.path.join(HERE, "data.js"), "w").write(s)
    print("data.js", round(len(s) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
