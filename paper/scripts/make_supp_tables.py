"""Supplementary tables S2 (sensitivity scenarios) and S3 (single-tower solver benchmark)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.dirname(HERE)
N = json.load(open(os.path.join(PAPER, "data", "numbers.json")))
PN = {"c_insp": "Inspection cost", "c_hfmi": "HFMI cost", "c_fes": "Fe-SMA cost", "c_int": "Internal access cost",
      "c_ext": "Rope access cost", "c_reinsp": "Mid-term inspection factor", "c_lp": "Lost production [kEUR/h]",
      "pod_x0": "Detection size $a_{50}$", "pod_b": "Detection slope $b$", "pod2_x0_patch": "$a_{50}$ through a patch",
      "r_H": "HFMI stress factor", "r_F": "Fe-SMA stress factor", "p_db": "Fe-SMA debonding probability",
      "T1": "Re-inspection time"}
SKIP = {"c_lp": {0.12}, "pod_x0": {2.0, 3.0}}
S = N["sens"]["rows"]; R = N["scen_rules"]["rows"]
def f(x, d=0, sign=False):
    x = 0.0 if abs(x) < 0.5 * 10 ** -d else x
    t = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return t.replace("-", "$-$")


rows = []
for p, lab in PN.items():
    cand = sorted([n for n in R if n.startswith(f"A24u|{p}=") and float(n.split("=")[1]) not in SKIP.get(p, set())],
                  key=lambda n: float(n.split("=")[1]))
    for i, lh in enumerate(("lo", "hi")):
        r = S[f"{p}_{lh}"]; rr = R[cand[i]]
        v = cand[i].split("=")[1]
        if p.startswith("c_") and p not in ("c_reinsp", "c_lp"):
            v += r"$\times$"
        fam = f"{rr['family_med']:.0f}" if rr["family_med"] is not None else "--"
        rows.append(f"{lab if i == 0 else ''} & {v} & {f(r['change1'], 0, True)} & {f(r['reinsp_med'])} & "
                    f"{f(r['regret_at1'], 1)} & {f(rr['ladder_med'], 1)} & {fam} \\\\")
for n, lab in (("A24u|pod_x0=2", "Field detection, $a_{50}$"), ("A24u|pod_x0=3", "")):
    rr = R[n]; pd = N["pod"][n.split("=")[1]]
    rows.append(f"{lab} & {n.split('=')[1]}\\,mm & {f(pd['change1'], 0, True)} & -- & -- & {f(rr['ladder_med'], 1)} & {f(rr['family_med'])} \\\\")
open(os.path.join(PAPER, "manuscript", "tables", "tab_sens_supp.tex"), "w").write(
    "\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\nParameter & Value & $\\Delta C_{1\\%}$ & Re-insp. & Regret & Ladder & Best family \\\\\n"
    " & & [\\%] & [\\%] & [\\%] & [\\%] & [\\%] \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
B = N["bench"]
lab = {"A8u": "A, 8 details", "A24u": "A", "W24u": "W", "B24u": "B", "A24L": "L", "A24t": "A, 24 options"}
rows = []
for k, l in lab.items():
    b = B[k]
    rows.append(f"{l} & " + " & ".join(f"{b[m]['HV']:.4f}" for m in ("W", "PBI", "NSGA", "NSGA10")) + " & "
                + " & ".join(f"{b[m]['HVeng']:.4f}" for m in ("W", "PBI", "NSGA", "NSGA10")) + " \\\\")
open(os.path.join(PAPER, "manuscript", "tables", "tab_bench_supp.tex"), "w").write(
    "\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n& \\multicolumn{4}{c}{Hypervolume ratio} & \\multicolumn{4}{c}{Hypervolume, exact cost and log risk} \\\\\n"
    "Case & W & PBI & NSGA & NSGA10 & W & PBI & NSGA & NSGA10 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("ok")
