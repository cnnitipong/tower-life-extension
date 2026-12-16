import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
ROOT = os.path.dirname(PAPER)
sys.path.insert(0, os.path.join(ROOT, "ideaA_lte"))
sys.path.insert(0, ROOT)

from farm_opt import Farm, METHODS, baselines, _nd
from farm import FOUT

out = {}
for farm in ("F30", "F12"):
    F = Farm(farm)
    L = json.load(open(os.path.join(FOUT, f"{farm}_layout.json")))
    ref = np.load(os.path.join(FOUT, f"{farm}_ref.npz"))["A"]
    A = np.unique(np.vstack([ref] + [np.load(os.path.join(FOUT, f"{farm}_{m}_s{s}.npz"))["A"]
                                     for m in METHODS for s in range(20)]), axis=0)
    Aopt, Fopt = _nd(A, F.F_exact(A))
    B = baselines(F)["uniform reliability target"]
    Fu = F.F_exact(B)
    plans = {}
    for lab, tgt in (("opt01", 0.1), ("opt03", 0.3), ("opt1", 1.0)):
        j = int(np.argmin(np.abs(np.log(Fopt[:, 1] / tgt))))
        plans[lab] = dict(EN=float(Fopt[j, 1]), cost=float(Fopt[j, 0]), A=Aopt[j].reshape(F.T, F.nd).tolist(),
                          P=F.tower_P(Aopt[j])[0].tolist())
    j = int(np.argmin(np.abs(np.log(Fu[:, 1] / 0.3))))
    plans["uni03"] = dict(EN=float(Fu[j, 1]), cost=float(Fu[j, 0]), A=B[j].reshape(F.T, F.nd).tolist(),
                          P=F.tower_P(B[j])[0].tolist())
    A0 = np.zeros((1, F.T * F.nd), int)
    plans["none"] = dict(EN=float(F.tower_P(A0)[0].sum()), cost=0.0, A=A0.reshape(F.T, F.nd).tolist(),
                         P=F.tower_P(A0)[0].tolist())
    out[farm] = dict(pos=L["pos"], mult=L["mult"], members=L["members"],
                     low=[bool(F.info[k]["low_toughness"]) for k in F.members],
                     z=[float(d["z"]) for d in F.I[0].dets], plans=plans)
    print(farm, {k: (round(v["EN"], 3), round(v["cost"])) for k, v in plans.items()}, flush=True)
json.dump(out, open(os.path.join(PAPER, "data", "farm_plans.json"), "w"))
