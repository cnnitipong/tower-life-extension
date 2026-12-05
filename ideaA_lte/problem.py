"""Life-extension inspection/retrofit planning of a wind turbine tower as a QUBO.

Variables
  x[i, a]  one-hot per fatigue detail i over the 6 options of rbi.OPTIONS
  yI[z]    internal access (platforms, lift, safety set-up) opened in tower section z
  yE[z]    external rope-access team mobilised for section z (needed by Fe-SMA patches)

Objectives (all minimised)
  cost     direct cost [kEUR]  (+ lost production in the bi-objective form)
  down     turbine downtime [h]
  risk     second-order series-system expansion of P(any detail fails in the
           15-yr extension | survived 20 yr):
               R2(x) = sum_i p_i(x_i) - sum_{i<j} E_U[p_i(x_i|U) p_j(x_j|U)]
           (exactly quadratic in x; the exact P_sys is used to evaluate fronts)
Constraints (QUBO penalties)
  one-hot per detail (handled natively by the annealer's one-hot moves)
  x[i,a] <= yI[z(i)] for a != none,  x[i,a] <= yE[z(i)] for Fe-SMA options:
      penalty  x[i,a] (1 - y)
"""
from __future__ import annotations

import functools
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import rbi  # noqa: E402
import tower  # noqa: E402
from mooce.anneal import VarStructure  # noqa: E402
from mooce.qubo import QuadModel  # noqa: E402

OUT = os.path.join(ROOT, "results", "ideaA")
os.makedirs(OUT, exist_ok=True)

GAMMA_MF = 1.15          # fatigue resistance partial factor used in the original design
LOST_PROD = 0.12         # kEUR per hour of downtime (5 MW x CF 0.40 x 60 EUR/MWh)

# ---------------------------------------------------------------- unit costs (kEUR, h)
UNIT = dict(
    insp_fix=0.30, insp_m=0.070, insp_h_m=0.25, insp_h_fix=0.5,       # MPI + PAUT incl. coating
    hfmi_fix=0.40, hfmi_m=0.060, hfmi_h_m=0.30, hfmi_h_fix=0.5,       # weld-toe HFMI (outer toe)
    fes_fix=1.50, fes_m=0.90, fes_h_m=0.60, fes_h_fix=4.0,            # prestressed Fe-SMA strips, both
                                                                       # tension sides (arc = pi D / 2)
    int_cost={1: 0.8, 2: 2.0, 3: 3.0}, int_h={1: 2.0, 2: 3.0, 3: 4.0},
    ext_cost={1: 6.0, 2: 8.0, 3: 10.0}, ext_h={1: 8.0, 2: 10.0, 3: 12.0},
)

INSTANCES = {
    # name: site, detail indices (None = all 24), past service [yr], model, parameter overrides
    "A8": ("A", list(range(8)), 20.0, "v1", ()),
    "A24": ("A", None, 20.0, "v1", ()),
    "W24": ("W", None, 20.0, "v1", ()),
    "B24": ("B", None, 25.0, "v1", ()),
    # v2: fatigue + ULS fracture under the extension-maximum storm + mid-term re-inspection
    "A8u": ("A", list(range(8)), 20.0, "v2", ()),
    "A24u": ("A", None, 20.0, "v2", ()),
    "W24u": ("W", None, 20.0, "v2", ()),
    "B24u": ("B", None, 25.0, "v2", ()),
    "A24L": ("A", None, 20.0, "v2", (("K_mat", 50.0 * 1000 ** 0.5),)),   # low toughness (cold / old steel)
    "A24n": ("A", None, 20.0, "v2", (("uls", 0.0),)),                   # v2 without ULS (study only)
    # v3: re-inspection time is a decision (5, 7.5 or 10 yr), per detail; one access campaign
    # per section and time
    "A24t": ("A", None, 20.0, "v2", (("multiT1", 1.0),)),
    "W24t": ("W", None, 20.0, "v2", (("multiT1", 1.0),)),
    "B24t": ("B", None, 25.0, "v2", (("multiT1", 1.0),)),
    "A24Lt": ("A", None, 20.0, "v2", (("K_mat", 50.0 * 1000 ** 0.5), ("multiT1", 1.0))),
}
T1_MULTI = (5.0, 7.5, 10.0)
T1_REF = 7.5             # time at which the mid-term cost factor reinsp_disc (0.8) applies
BENCH_V2 = ["A8u", "A24u", "W24u", "B24u", "A24L"]
UNIT.update(int2_cost={1: 0.8 * 0.8, 2: 0.8 * 2.0, 3: 0.8 * 3.0}, reinsp_disc=0.8, reinsp_patch=1.5)


def needs(a):
    """Access campaigns an option needs: 'I' internal now, 'E' rope access now, 'I2_r' internal
    access at the r-th mid-term campaign time."""
    b, r = a % 6, a // 6
    out = []
    if b > 0:
        out.append("I")
    if b in (4, 5):
        out.append("E")
    if r >= 1:
        out.append(f"I2_{r}")
    return out


def time_factor(T, Ts):
    """Cost factor of a mid-term campaign at T relative to T1_REF (3 %/yr discounting,
    0.8 = 1.03^-7.5); only applied when the time is a decision (several times offered)."""
    return 0.8 ** ((T - T1_REF) / T1_REF) if len(Ts) > 1 else 1.0


def _lengths(d):
    if d["kind"] == "door":
        return 3.7, 2.5                          # inspected weld length, patch length (one edge)
    circ = np.pi * d["D"]
    return circ, circ / 2


def option_costs(dets, K=6, U=None, Ts=(T1_REF,)):
    U = UNIT if U is None else U
    n = len(dets)
    c = np.zeros((n, K)); h = np.zeros((n, K))
    for i, d in enumerate(dets):
        Li, Lp = _lengths(d)
        ci, hi = U["insp_fix"] + U["insp_m"] * Li, U["insp_h_fix"] + U["insp_h_m"] * Li
        Lh = Li if d["kind"] != "door" else 3.7
        ch, hh = U["hfmi_fix"] + U["hfmi_m"] * Lh, U["hfmi_h_fix"] + U["hfmi_h_m"] * Lh
        cf, hf = U["fes_fix"] + U["fes_m"] * Lp, U["fes_h_fix"] + U["fes_h_m"] * Lp
        c[i, :6] = [0, ci, ch, ci + ch, cf, ci + cf]
        h[i, :6] = [0, hi, hh, hi + hh, hf, hi + hf]
        for r in range(1, K // 6):
            tf = time_factor(Ts[r - 1], Ts)
            for b in range(6):
                f = U["reinsp_patch"] if b in (4, 5) else 1.0
                c[i, 6 * r + b] = c[i, b] + tf * U["reinsp_disc"] * f * ci
                h[i, 6 * r + b] = h[i, b] + f * hi
    return c, h


@functools.lru_cache(maxsize=None)
def _site_tables(site, t_past, model="v1", over=()):
    if model == "v2":
        return _site_tables_v2(site, t_past, over)
    fn = os.path.join(OUT, f"tables_{site}_{int(t_past)}.pkl")
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    md = tower.modal()
    omA, dets = tower.annual_omega("A", md)
    FAT = np.array([d["FAT"] for d in dets])
    dA = omA / (2e6 * FAT ** 3)
    kappa = 1.0 / (GAMMA_MF ** 3 * 20 * dA.max())  # governing detail designed to D20 = 1 with gamma_Mf
    om, _ = tower.annual_omega(site, md)
    dvec = kappa * om / (2e6 * FAT ** 3)
    t_mm = np.array([d["t_mm"] for d in dets])
    P = dict(rbi.PAR); P["T_past"] = t_past
    psi, cal = rbi.calibrate_psi(P)
    tab = rbi.build_tables(dvec, t_mm, P=P, psi=psi)
    res = dict(dets=dets, dvec=dvec, t_mm=t_mm, kappa=kappa, psi=psi, cal=cal, tab=tab, P=P,
               f_modal=(md["omega"] / 2 / np.pi).tolist())
    pickle.dump(res, open(fn, "wb"))
    return res


def _site_tables_v2(site, t_past, over):
    import rbi2
    tag = "".join(f"_{k}{v:.0f}" if (abs(v) >= 10 or v == int(v)) else f"_{k}{v:g}" for k, v in over)
    fn = os.path.join(OUT, f"tables2_{site}_{int(t_past)}{tag}.pkl")
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    S1 = _site_tables(site, t_past, "v1", ())
    over_d = dict(over)
    scf_door = over_d.pop("scf_door", None)          # shell SCF, original design recalibrated
    scf_fix = over_d.pop("scf_door_fix", None)       # shell SCF, original design (kappa) kept
    door_ang = over_d.pop("door_ang", None)          # door azimuth [deg] (default 200)
    if scf_door is not None or scf_fix is not None or door_ang is not None:
        # door damage rate scales with (SCF / 1.6)^3 and with the wind-rose factor of the door
        # azimuth; with scf_door / door_ang the original design is recalibrated so that the
        # governing detail at site A still reaches D20 = 1 / gamma_Mf^3 (kappa recomputed); with
        # scf_door_fix the tower was designed for 1.6 and kappa is kept
        S1 = dict(S1)
        SA = _site_tables("A", 20.0, "v1", ())
        door = np.array([d["kind"] == "door" for d in S1["dets"]])
        scf = scf_fix if scf_fix is not None else (scf_door if scf_door is not None else 1.60)
        fac = np.where(door, (scf / 1.60) ** 3, 1.0)
        if door_ang is not None:
            th = np.deg2rad(np.arange(12) * 30.0)
            rf = lambda a: np.sum(tower.ROSE * np.abs(np.cos(np.deg2rad(a) - th)) ** 3)
            fac = fac * np.array([rf(d["ang"] - 200.0 + door_ang) / rf(d["ang"]) if k else 1.0
                                  for d, k in zip(S1["dets"], door)])
        if scf_fix is not None:
            kappa_new = S1["kappa"]
        else:
            dA = SA["dvec"] / SA["kappa"] * fac
            kappa_new = 1.0 / (GAMMA_MF ** 3 * 20 * dA.max())
        S1["dvec"] = S1["dvec"] / S1["kappa"] * fac * kappa_new
        S1["kappa"] = kappa_new
        S1["dets"] = [dict(d, SCF=scf) if d["kind"] == "door" else d for d in S1["dets"]]
    scf_fe = over_d.pop("scf_fe", None)               # all SCFs from the full-tower shell and weld-notch models; 1: kappa kept, 2: refitted
    if scf_fe:
        # hot-spot SCFs (full-tower shell model, IIW 0.4t/1.0t) mapped to the nominal FAT 71 curve with the
        # hot-spot class FAT 90: base 1.56 and flanges 1.40 / 1.48 -> x 71/90; door and girth welds from the
        # effective notch stress (r = 1 mm, FAT 225): SCF_eq = K_w FAT / 225 = 2.27 (door) and 1.06 (girth, e = 0.1t)
        S1 = dict(S1)
        new = []
        for d in S1["dets"]:
            if d["kind"] == "door":
                new.append(2.27)
            elif d["kind"] == "girth":
                new.append(1.06)
            elif d["z"] < 1.0:
                new.append(1.56 * 71 / 90)
            elif d["z"] < 40.0:
                new.append(1.40 * 71 / 90)
            else:
                new.append(1.48 * 71 / 90)
        new = np.array(new)
        old = np.array([d["SCF"] for d in S1["dets"]])
        fac = (new / old) ** 3
        if scf_fe == 2:                                # design recalibrated with these SCFs (kappa refitted)
            SA = _site_tables("A", 20.0, "v1", ())
            kappa_new = 1.0 / (GAMMA_MF ** 3 * 20 * (SA["dvec"] / SA["kappa"] * fac).max())
            S1["dvec"] = S1["dvec"] / S1["kappa"] * fac * kappa_new
            S1["kappa"] = kappa_new
        else:
            S1["dvec"] = S1["dvec"] * fac
        S1["dets"] = [dict(d, SCF=float(v)) for d, v in zip(S1["dets"], new)]
    aero = over_d.pop("aero", None)                   # OpenFAST damage sums instead of spectral, kappa kept
    if aero is not None:
        # 1: OpenFAST/spectral ratio per detail for the site's turbulence class; 2: site A behind a
        # turbine 7 D upwind (all directions waked); 3: as 1 but never below the spectral value
        import json as _json
        a = _json.load(open(os.path.join(OUT, "aero", "aero_summary.json")))
        cls = "wake" if aero == 2 else {"A": "I16", "B": "I14", "W": "I18"}[site]
        r = np.array(a["aero"][cls]["omega"]) / np.array(a["spectral"]["A" if aero == 2 else site])
        if aero == 3:
            r = np.maximum(r, 1.0)
        S1 = dict(S1)
        S1["dvec"] = S1["dvec"] * r
    corr = over_d.pop("corr", None)                   # uniform wall loss by corrosion [mm], kappa kept
    if corr is not None:
        # stress ranges grow with t / (t - dt) (section modulus ~ t), damage with its cube; the
        # thinner wall also enters the crack-growth and storm-fracture check
        S1 = dict(S1)
        t0 = np.asarray(S1["t_mm"], float)
        S1["dvec"] = S1["dvec"] * (t0 / (t0 - corr)) ** 3
        S1["t_mm"] = t0 - corr
    P = dict(rbi2.PAR2); P["T_past"] = t_past
    P.update(over_d)
    if P.get("multiT1"):
        P["T1_set"] = T1_MULTI
    tab = rbi2.build_tables(S1["dvec"], S1["t_mm"], S1["dets"], P=P, psi=S1["psi"])
    res = dict(S1); res["tab"] = tab; res["P"] = P
    pickle.dump(res, open(fn, "wb"))
    return res


# ---------------------------------------------------------------- sensitivity scenarios
# A scenario name is "<instance>|key=value|key=value". Keys starting with "c_" change costs
# (c_insp, c_hfmi, c_fes, c_int, c_ext: factors on unit costs; c_reinsp: mid-term inspection
# cost factor; c_lp: lost production kEUR/h); any other key overrides an rbi2.PAR2 parameter.
COST_KEYS = ("c_insp", "c_hfmi", "c_fes", "c_int", "c_ext", "c_reinsp", "c_lp")


def parse_name(name):
    base, *kv = name.split("|")
    site, idx, t_past, model, over = INSTANCES[base]
    cost, prob = {}, dict(over)
    for item in kv:
        k, v = item.split("=")
        (cost if k in COST_KEYS else prob)[k] = float(v)
    return base, site, idx, t_past, model, tuple(sorted(prob.items())), cost


def fname(name):
    return name.replace("|", "__").replace("=", "-")


def scenario_unit(cost):
    import copy
    U = copy.deepcopy(UNIT)
    for k, keys in (("c_insp", ("insp_fix", "insp_m")), ("c_hfmi", ("hfmi_fix", "hfmi_m")),
                    ("c_fes", ("fes_fix", "fes_m"))):
        for q in keys:
            U[q] *= cost.get(k, 1.0)
    for z in U["int_cost"]:
        U["int_cost"][z] *= cost.get("c_int", 1.0)
        U["int2_cost"][z] *= cost.get("c_int", 1.0)
        U["ext_cost"][z] *= cost.get("c_ext", 1.0)
    if "c_reinsp" in cost:
        U["reinsp_disc"] = cost["c_reinsp"]
    return U, cost.get("c_lp", LOST_PROD)


class Instance:
    def __init__(self, name):
        base, site, idx, t_past, model, over, cost = parse_name(name)
        S = _site_tables(site, t_past, model, over)
        self.unit, self.lp = scenario_unit(cost)
        self.model = model
        idx = list(range(len(S["dets"]))) if idx is None else idx
        self.name, self.site, self.idx, self.t_past = name, site, idx, t_past
        self.dets = [S["dets"][i] for i in idx]
        self.dvec, self.t_mm, self.psi, self.P = S["dvec"][idx], S["t_mm"][idx], S["psi"], S["P"]
        tab = S["tab"]
        self.tab = dict(tab)
        self.tab["p"] = tab["p"][idx]
        # posterior of U given survival of *these* details only would differ slightly; we keep
        # the full-tower posterior (all 24 details survived) for every instance.
        self.nd = len(idx)
        self.K = K = self.tab["p"].shape[1]
        self.T1s = tuple(self.P.get("T1_set") or (self.P.get("T1", T1_REF),)) if K > 6 else ()
        nT = K // 6 - 1
        self.c, self.h = option_costs(self.dets, K, self.unit, self.T1s)
        self.secs = sorted({d["sec"] for d in self.dets})
        nd = self.nd
        self.n_x = K * nd
        ns = len(self.secs)
        self.yI = {z: self.n_x + k for k, z in enumerate(self.secs)}
        self.yE = {z: self.n_x + ns + k for k, z in enumerate(self.secs)}
        self.ykey = {"I": self.yI, "E": self.yE}
        U = self.unit
        self.ycost = {"I": U["int_cost"], "E": U["ext_cost"]}
        self.yh = {"I": U["int_h"], "E": U["ext_h"]}
        for r in range(1, nT + 1):
            key = f"I2_{r}"
            self.ykey[key] = {z: self.n_x + (1 + r) * ns + k for k, z in enumerate(self.secs)}
            tf = time_factor(self.T1s[r - 1], self.T1s)
            self.ycost[key] = {z: tf * v for z, v in U["int2_cost"].items()}
            self.yh[key] = U["int_h"]
        self.yI2 = self.ykey.get("I2_1", {})
        self.n = self.n_x + (2 + nT) * ns
        self.struct = VarStructure(self.n, groups=[np.arange(K * i, K * i + K) for i in range(nd)])
        self.s1, s2 = rbi.risk_terms(self.tab)
        self.s2 = s2
        self._build_models()

    # ------------------------------------------------------------ QUBO models
    def var(self, i, a):
        return self.K * i + a

    def _need_mask(self, A, key, z):
        """(k,) bool: some detail of section z in plans A needs access campaign key."""
        m = np.array([d["sec"] == z for d in self.dets])
        Am = A[:, m]
        if key == "I":
            return ((Am % 6) > 0).any(1)
        if key == "E":
            return np.isin(Am % 6, (4, 5)).any(1)
        return (Am // 6 == int(key[3:])).any(1)

    def _build_models(self):
        n, nd, K = self.n, self.nd, self.K
        cost = np.zeros(n); down = np.zeros(n)
        for i in range(nd):
            for a in range(K):
                cost[self.var(i, a)] = self.c[i, a]
                down[self.var(i, a)] = self.h[i, a]
        for key, ymap in self.ykey.items():
            for z, v in ymap.items():
                cost[v] = self.ycost[key][z]; down[v] = self.yh[key][z]
        self.m_cost = QuadModel.linear(cost)
        self.m_down = QuadModel.linear(down)
        self.m_total = QuadModel.linear(cost + self.lp * down)
        # risk: R2 = sum s1 - sum_{i<j} s2
        J = np.zeros((n, n)); h = np.zeros(n)
        for i in range(nd):
            for a in range(K):
                h[self.var(i, a)] = self.s1[i, a]
        for i in range(nd):
            for j in range(i + 1, nd):
                blk = -self.s2[i, :, j, :]
                J[K * i:K * i + K, K * j:K * j + K] = blk
                J[K * j:K * j + K, K * i:K * i + K] = blk.T
        self.m_risk = QuadModel(n, J, h, 0.0)
        self.m_risk1 = QuadModel.linear(h)                 # first-order (independence) form
        # access penalty sum x(1-y)
        Jp = np.zeros((n, n)); hp = np.zeros(n)
        for i, d in enumerate(self.dets):
            z = d["sec"]
            for a in range(K):
                v = self.var(i, a)
                for key in needs(a):
                    y = self.ykey[key][z]
                    hp[v] += 1.0; Jp[v, y] -= 1.0; Jp[y, v] -= 1.0
        self.pen_access = QuadModel(n, Jp, hp, 0.0)

    def models(self, form):
        if form == "bi":
            return [self.m_total, self.m_risk]
        if form == "tri":
            return [self.m_cost, self.m_down, self.m_risk]
        raise ValueError(form)

    # ------------------------------------------------------------ decoding
    def plans(self, X):
        """Detail options (k x nd) from binary states."""
        X = np.atleast_2d(X)
        return X[:, : self.n_x].reshape(len(X), self.nd, self.K).argmax(2)

    def encode(self, A):
        """Binary states with the cheapest feasible access variables for plans A."""
        A = np.atleast_2d(A)
        X = np.zeros((len(A), self.n), np.int8)
        r = np.arange(len(A))
        for i in range(self.nd):
            X[r, self.var(i, 0) + A[:, i]] = 1
        for key, ymap in self.ykey.items():
            for z, v in ymap.items():
                X[:, v] = self._need_mask(A, key, z)
        return X

    def repair(self, X):
        """Keep the detail choices, reset access variables to the cheapest feasible values."""
        X = np.atleast_2d(X)
        ok = self.struct.is_feasible(X)
        return self.encode(self.plans(X[ok]))

    def feasible(self, X):
        X = np.atleast_2d(X)
        ok = self.struct.is_feasible(X)
        return ok & (self.pen_access.energy(X) < 0.5)

    # ------------------------------------------------------------ objectives
    def F(self, A, form="bi", risk="R2"):
        """Objective rows for plans A (k x nd ints). risk: 'R2', 'R1' or 'exact'."""
        X = self.encode(A)
        cols = [m.energy(X) for m in self.models(form)[:-1]]
        if risk == "R2":
            cols.append(self.m_risk.energy(X))
        elif risk == "R1":
            cols.append(self.m_risk1.energy(X))
        else:
            cols.append(rbi.psys_exact(self.tab, A))
        return np.column_stack(cols)

    def F_fast(self, A, form="bi"):
        """Vectorised objectives (R2 risk) directly from plan integers; for large batches."""
        A = np.atleast_2d(A)
        k = len(A)
        rows = np.arange(self.nd)
        c = self.c[rows, A]; h = self.h[rows, A]
        cost = c.sum(1); down = h.sum(1)
        for key, ymap in self.ykey.items():
            for z in ymap:
                on = self._need_mask(A, key, z)
                cost = cost + on * self.ycost[key][z]
                down = down + on * self.yh[key][z]
        r = self.s1[rows, A].sum(1)
        for i in range(self.nd):
            for j in range(i + 1, self.nd):
                r -= self.s2[i, A[:, i], j, A[:, j]]
        if form == "bi":
            return np.column_stack([cost + self.lp * down, r])
        return np.column_stack([cost, down, r])


if __name__ == "__main__":
    for name in (sys.argv[1:] or INSTANCES):
        I = Instance(name)
        _, site, _, t_past, model, over, _ = parse_name(name)
        S = _site_tables(site, t_past, model, over)
        A0 = np.zeros((1, I.nd), int)
        print(name, "kappa", round(S["kappa"], 4), "psi", round(S["psi"], 4), "cal", S["cal"], "n vars", I.n)
        for lab, A in (("none", A0), ("insp all", A0 + 1), ("insp+hfmi all", A0 + 3), ("insp+fes all", A0 + 5)):
            print(f"   {lab:14s}", np.round(I.F(A, "tri", "exact")[0], 5), "R2", round(I.F(A, 'bi')[0, 1], 5),
                  "R1", round(I.F(A, 'bi', 'R1')[0, 1], 5))
        Xr = I.struct.random_states(5, np.random.default_rng(0))
        Ar = I.plans(Xr)
        assert np.allclose(I.F(Ar, "tri"), I.F_fast(Ar, "tri"))
