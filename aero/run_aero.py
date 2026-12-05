"""Time-domain aeroelastic simulations of the NREL 5-MW land-based turbine (OpenFAST 5.0, r-test
v5.0.0 model, DISCON baseline controller) for tower fatigue, DLC 1.2 style: normal turbulence,
11 mean wind speeds 4-24 m/s, 6 seeds, 660 s with the first 60 s discarded.

  python run_aero.py cases            list the cases
  python run_aero.py run [n_par]      run all missing cases (n_par parallel, default 6)
  python run_aero.py one <case>       run one case

Each case keeps only the tower moment channels (results/ideaA/aero/runs/<case>.npz).
Cases: I = 0.14, 0.16, 0.18 (sites B, A, W) and 'wake' (site A ambient, 7 D behind an upstream
turbine with a meandering wake deficit and added wake turbulence).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OF = os.path.join(HERE, "rtest", "glue-codes", "openfast")
TPL = os.path.join(OF, "5MW_Land_DLL_WTurb")
OUT = os.path.join(ROOT, "results", "ideaA", "aero", "runs")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
import turbgen as tg  # noqa: E402

U_BINS = np.arange(4.0, 24.01, 2.0)
SEEDS = range(6)
CLASSES = {"I14": 0.14, "I16": 0.16, "I18": 0.18, "wake": 0.16}
T_SIM, T_SKIP, DT_OUT = 660.0, 60.0, 0.05
# steady operating point of the NREL 5-MW (Jonkman et al. 2009): rotor rpm and pitch [deg]
OP = {4: (7.2, 0.0), 6: (7.6, 0.0), 8: (9.2, 0.0), 10: (11.4, 0.0), 12: (12.1, 3.8), 14: (12.1, 8.7),
      16: (12.1, 12.1), 18: (12.1, 15.0), 20: (12.1, 17.5), 22: (12.1, 19.9), 24: (12.1, 22.4)}
# thrust coefficient of the 5-MW (for the upstream wake deficit), rough steady values
CT = {4: 0.82, 6: 0.80, 8: 0.79, 10: 0.74, 12: 0.47, 14: 0.31, 16: 0.22, 18: 0.17, 20: 0.13, 22: 0.10, 24: 0.08}
GAGE_ND = [2, 4, 6, 8, 10, 12, 14, 16, 18]          # of 20 ElastoDyn tower nodes
CHANNELS = (["Time", "TwrBsMxt", "TwrBsMyt"] + [f"TwHt{k}MLxt" for k in range(1, 10)] +
            [f"TwHt{k}MLyt" for k in range(1, 10)] + ["YawBrMxp", "YawBrMyp", "RotSpeed", "BldPitch1", "GenPwr",
                                                    "Wind1VelX"])


def cases():
    return [f"{c}_U{int(u):02d}_s{s}" for c in CLASSES for u in U_BINS for s in SEEDS
            if not (c == "wake" and s >= 3)]


def _sub(lines, key, val):
    for i, ln in enumerate(lines):
        parts = ln.split()
        if key in parts[1:6] and parts.index(key) >= 1 and "-" in parts[parts.index(key) + 1:parts.index(key) + 2]:
            lines[i] = f"{val}    {key}    - set by run_aero.py\n"
            return lines
    raise KeyError(key)


def setup(case):
    cls, ustr, sstr = case.split("_")
    U, seed = float(ustr[1:]), int(sstr[1:])
    d = os.path.join(OF, "case_" + case)
    os.makedirs(d, exist_ok=True)
    # wind
    wake = None
    if cls == "wake":
        a_ind = 0.5 * (1 - np.sqrt(1 - CT[int(U)]))
        i_add = 0.73 * a_ind ** 0.8355 * 0.16 ** 0.0325 * 7.0 ** -0.32       # Crespo & Hernandez (1996)
        wake = dict(D=126.0, x_D=7.0, Ct=CT[int(U)], I_add=i_add * U)          # std of added turbulence [m/s]
    g, y, z = tg.generate(U, CLASSES[cls], 1000 * seed + int(U) + 17 * list(CLASSES).index(cls), T=T_SIM + 30,
                          wake=wake)
    tg.write_bts(os.path.join(d, "wind.bts"), g, y, z, 0.05, U, 90.0)
    # inflow
    L = open(os.path.join(OF, "5MW_Baseline", "NRELOffshrBsline5MW_InflowWind_12mps.dat")).readlines()
    L = _sub(L, "FileName_BTS", '"wind.bts"')
    open(os.path.join(d, "InflowWind.dat"), "w").writelines(L)
    # fst
    L = open(os.path.join(TPL, "5MW_Land_DLL_WTurb.fst")).readlines()
    L = _sub(L, "TMax", f"{T_SIM}")
    L = _sub(L, "InflowFile", '"InflowWind.dat"')
    L = _sub(L, "DT_Out", f"{DT_OUT}")
    L = _sub(L, "TStart", f"{T_SKIP}")
    L = _sub(L, "OutFileFmt", "2")
    L = _sub(L, "SumPrint", "False") if any(" SumPrint " in x for x in L) else L
    L = list(L)
    open(os.path.join(d, "case.fst"), "w").writelines(L)
    # ElastoDyn: operating point, tower gages, outputs
    L = open(os.path.join(TPL, "NRELOffshrBsline5MW_Onshore_ElastoDyn.dat")).readlines()
    rpm, pitch = OP[int(U)]
    for k in (1, 2, 3):
        L = _sub(L, f"BlPitch({k})", f"{pitch}")
    L = _sub(L, "RotSpeed", f"{rpm}")
    L = _sub(L, "NTwGages", "9")
    L = _sub(L, "TwrGagNd", ", ".join(str(n) for n in GAGE_ND))
    i0 = next(i for i, x in enumerate(L) if x.split()[:1] == ["OutList"])
    i1 = next(i for i in range(i0 + 1, len(L)) if L[i].startswith("END"))
    L = L[:i0 + 1] + [f'"{c}"\n' for c in CHANNELS[1:] if c not in ("RotSpeed", "BldPitch1", "GenPwr", "Wind1VelX")] + \
        ['"RotSpeed"\n', '"BlPitch1"\n'] + L[i1:]
    L = list(L)
    open(os.path.join(d, "NRELOffshrBsline5MW_Onshore_ElastoDyn.dat"), "w").writelines(L)
    for fn in ("NRELOffshrBsline5MW_Onshore_ElastoDyn_Tower.dat", "NRELOffshrBsline5MW_Onshore_AeroDyn.dat",
               "NRELOffshrBsline5MW_Onshore_ServoDyn.dat"):
        L = open(os.path.join(TPL, fn)).readlines()
        if os.name == "nt":                                   # Windows: release DISCON.dll
            L = [x.replace("DISCON.dylib", "DISCON.dll") for x in L]
        open(os.path.join(d, fn), "w").writelines(L)
    return d


def read_outb(fn):
    """OpenFAST binary output, all FileIDs (1 with time, 2 without, 3 uncompressed, 4 with channel length)."""
    with open(fn, "rb") as f:
        fid = int(np.fromfile(f, "<i2", 1)[0])
        lname = int(np.fromfile(f, "<i2", 1)[0]) if fid == 4 else 10
        nch = int(np.fromfile(f, "<i4", 1)[0]); nt = int(np.fromfile(f, "<i4", 1)[0])
        if fid == 1:
            ts, toff = np.fromfile(f, "<f8", 2)
        else:
            t1, dt = np.fromfile(f, "<f8", 2)
        if fid == 3:
            cs, co = np.ones(nch), np.zeros(nch)
        else:
            cs = np.fromfile(f, "<f4", nch).astype(float); co = np.fromfile(f, "<f4", nch).astype(float)
        nd = int(np.fromfile(f, "<i4", 1)[0]); f.read(nd)
        names = [f.read(lname).decode(errors="replace").strip() for _ in range(nch + 1)]
        f.read(lname * (nch + 1))
        tt = np.fromfile(f, "<i4", nt) if fid == 1 else None
        raw = np.fromfile(f, "<f8" if fid == 3 else "<i2", nch * nt).astype(float).reshape(nt, nch)
    data = (raw - co) / cs
    time_ = (tt - toff) / ts if fid == 1 else t1 + dt * np.arange(nt)
    return dict(zip(names, [time_] + [data[:, k] for k in range(nch)]))


def run_one(case):
    fo = os.path.join(OUT, case + ".npz")
    if os.path.exists(fo):
        return case, "exists", 0.0
    t0 = time.time()
    d = setup(case)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    r = subprocess.run([os.environ.get("OPENFAST_EXE", "openfast"), "case.fst"], cwd=d, capture_output=True, text=True, env=env)
    ok = r.returncode == 0 and "terminated normally" in r.stdout
    if ok:
        res = read_outb(os.path.join(d, "case.outb"))
        np.savez_compressed(fo, **{k: np.asarray(v, np.float32) for k, v in res.items()})
        shutil.rmtree(d)
    else:
        open(os.path.join(d, "FAILED.log"), "w").write(r.stdout[-4000:] + r.stderr[-2000:])
    return case, "ok" if ok else "FAILED", time.time() - t0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cases":
        print(len(cases()), cases()[:5])
    elif cmd == "one":
        print(run_one(sys.argv[2]))
    elif cmd == "run":
        from multiprocessing import Pool
        npar = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        todo = [c for c in cases() if not os.path.exists(os.path.join(OUT, c + ".npz"))]
        print("todo", len(todo), flush=True)
        with Pool(npar) as p:
            for case, st, dt in p.imap_unordered(run_one, todo):
                print(case, st, round(dt), flush=True)
        print("AERO_DONE", flush=True)
