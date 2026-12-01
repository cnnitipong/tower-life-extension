"""Farm-level life-extension planning (Idea A, v4).

A farm of identical NREL 5-MW towers at site A, all 20 yr old, planned together.

Tower differences
  wake    Frandsen / IEC 61400-1 effective turbulence per wind direction (12-sector rose of
          tower.ROSE, 6 sub-directions per sector, Jensen wake width k = 0.075), turbulence-driven
          damage multiplier  m_t = sum_theta p_theta (I_theta / I_0)^3  (stress PSD ~ I^2 in the
          tower model, Dirlik damage ~ sigma^3), divided by the farm maximum (one tower type,
          designed to D20 = 1 / gamma_Mf^3 at the worst wake position, i.e. the single-tower A24u
          calibration), rounded into N_BINS classes;
  steel   a few towers from an older plate batch with low fracture toughness (K_mat 50).
Common cause
  The load/model variable U and the extension-maximum storm G are shared by every tower of
  the farm; the detail variables V_i are individual.  The farm survival evidence (every
  tower survived 20 yr) gives the farm posterior  w(U) ~ phi(U) prod_t prod_i s_ti(U).
  Every class table is re-weighted with it, so per-tower R2 risks add up to the farm
  expected number of tower failures E[N] (exact sum of per-tower P_sys), and the exact
  P(any farm failure) follows by quadrature over (U, G).
Class tables are stored as tables2_A_20_farmcls<code>.pkl so that the ordinary single-tower
Instance / exact.py machinery works on "A24u|farmcls=<code>".

Farm mobilisation (assumptions, kEUR, on top of the per-tower section access costs):
  MOB_NOW 5  inspection/HFMI crew now, if any tower gets any action now
  MOB_E  15  rope-access team, if any tower gets a Fe-SMA patch
  MOB_R  4   mid-term crew (5 x 0.8), if any tower is re-inspected

  python farm.py layout <farm>      layout, multipliers, classes
  python farm.py tables <farm>      class tables (raw + farm-posterior pickles)
  python farm.py jobs <farm>        per-class MILP jobs (4 option subsets) for xargs
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

from problem import OUT, Instance, _site_tables
import rbi2
import tower

FOUT = os.path.join(OUT, "farm")
os.makedirs(FOUT, exist_ok=True)

FARMS = {  # rows along the prevailing wind x columns across, spacing [D], low-toughness towers
    "F30": dict(rows=5, cols=6, s_row=7.0, s_col=5.0, n_low=6, seed=3, code=30),
    "F12": dict(rows=3, cols=4, s_row=7.0, s_col=5.0, n_low=2, seed=3, code=12),
}
N_BINS = 5
I0 = tower.SITES["A"]["Iref"]
V_HUB = 10.0
K_WAKE = 0.075
PREVAILING = 210.0           # deg, wind FROM (largest ROSE sector)
MOB = dict(now=5.0, E=15.0, R=4.0)
SUBSETS = {  # option subset tag -> (Fe-SMA allowed, re-inspection allowed)
    "": (True, True), "_noreinsp": (True, False), "_nofes": (False, True), "_nofes_noreinsp": (False, False)}


def layout(farm):
    f = FARMS[farm]
    th = np.deg2rad(PREVAILING)
    e_w = np.array([np.sin(th), np.cos(th)])          # unit vector pointing to where wind comes from
    e_c = np.array([e_w[1], -e_w[0]])
    pos = []
    for r in range(f["rows"]):
        for c in range(f["cols"]):
            pos.append(r * f["s_row"] * e_w + (c - (f["cols"] - 1) / 2) * f["s_col"] * e_c)
    return np.array(pos)                               # [D], x east, y north


def i_wake(s):
    """IEC 61400-1 (Frandsen) wake turbulence at s rotor diameters downstream."""
    return np.sqrt(0.9 / (1.5 + 0.3 * s * np.sqrt(V_HUB)) ** 2 + I0 ** 2)


def multipliers(pos, n_sub=6):
    n = len(pos)
    m = np.zeros(n)
    for k, p in enumerate(tower.ROSE):
        for j in range(n_sub):
            th = np.deg2rad(30.0 * k - 15.0 + (j + 0.5) * 30.0 / n_sub)
            e_w = np.array([np.sin(th), np.cos(th)])   # towards the upwind side
            I = np.full(n, I0)
            for t in range(n):
                d = pos - pos[t]
                s = d @ e_w                            # >0: upstream of t
                lat = np.abs(d[:, 0] * e_w[1] - d[:, 1] * e_w[0])
                up = (s > 0.5) & (lat < 0.5 + K_WAKE * s + 0.5)
                if up.any():
                    I[t] = i_wake(s[up].min())
            m += p / n_sub * (I / I0) ** 3
    return m


def classes(farm):
    f = FARMS[farm]
    pos = layout(farm)
    m = multipliers(pos)
    m = m / m.max()            # one tower type for the farm, designed for the worst wake position
    edges = np.linspace(m.min(), m.max(), N_BINS + 1)
    b = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, N_BINS - 1)
    rng = np.random.default_rng(f["seed"])
    low = np.zeros(len(m), bool)
    low[rng.choice(len(m), f["n_low"], replace=False)] = True
    cls, members = {}, []
    for t in range(len(m)):
        key = (int(b[t]), bool(low[t]))
        if key not in cls:
            cls[key] = len(cls)
        members.append(cls[key])
    members = np.array(members)
    info = []
    for key, k in cls.items():
        sel = members == k
        info.append(dict(k=k, bin=key[0], low_toughness=key[1], n=int(sel.sum()), mult=float(m[sel].mean()),
                         code=f["code"] * 100 + k, name=f"A24u|farmcls={f['code'] * 100 + k}"))
    return pos, m, members, info


def build_tables(farm):
    pos, m, members, info = classes(farm)
    S1 = _site_tables("A", 20.0, "v1", ())
    raw = {}
    for c in info:
        fn = os.path.join(FOUT, f"{farm}_cls{c['k']}_raw.pkl")
        if os.path.exists(fn):
            raw[c["k"]] = pickle.load(open(fn, "rb"))
            continue
        P = dict(rbi2.PAR2); P["T_past"] = 20.0
        if c["low_toughness"]:
            P["K_mat"] = 50.0 * 1000 ** 0.5
        tab = rbi2.build_tables(S1["dvec"] * c["mult"], S1["t_mm"], S1["dets"], P=P, psi=S1["psi"])
        raw[c["k"]] = (tab, P)
        pickle.dump(raw[c["k"]], open(fn, "wb"))
        print(farm, "class", c["k"], "tables done", flush=True)
    U = raw[0][0]["U"]
    logw = -0.5 * U ** 2
    for c in info:
        logw = logw + c["n"] * np.sum(np.log(np.maximum(raw[c["k"]][0]["surv"], 1e-300)), axis=0)
    wU = np.exp(logw - logw.max()); wU /= wU.sum()
    for c in info:
        tab, P = raw[c["k"]]
        t2 = dict(tab)
        t2["wU_tower"] = tab["wU"]
        t2["wU"] = wU
        t2["w"] = (wU[:, None] * tab["wG"][None, :]).ravel()
        res = dict(S1); res["tab"] = t2; res["P"] = P
        pickle.dump(res, open(os.path.join(OUT, f"tables2_A_20_farmcls{c['code']}.pkl"), "wb"))
    json.dump(dict(pos=pos.tolist(), mult=m.tolist(), members=members.tolist(), classes=info,
                   wU_farm=wU.tolist()), open(os.path.join(FOUT, f"{farm}_layout.json"), "w"), indent=1)
    return info


if __name__ == "__main__":
    cmd, farm = sys.argv[1], sys.argv[2]
    if cmd == "layout":
        pos, m, members, info = classes(farm)
        print("multipliers", np.round(np.sort(m), 3))
        for c in info:
            print(c)
        f = FARMS[farm]
        print(np.round(m.reshape(f["rows"], f["cols"]), 2))
    elif cmd == "tables":
        build_tables(farm)
    elif cmd == "jobs":
        _, _, _, info = classes(farm)
        for tag in SUBSETS:
            for c in info:
                print(f"{c['name']} " + " ".join(p for p in tag.split("_") if p))
