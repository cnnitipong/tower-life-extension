"""Guideline figure (greyscale): (a) A24u best-known front, risk-ladder plans, best top-k rule;
(b) median cost regret of the ladder vs the best fixed rule family over all scenarios;
(c) achieved P / target of the ladder."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from problem import OUT, Instance
from guide import reference, ladder
from studies import rule_plans
plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
cuts = (3, 1.5, 0.2, 0.05)
I = Instance("A24u"); _, Fr = reference(I, "A24u")
T = np.geomspace(0.002, 0.08, 25)
FL = I.F(np.array([ladder(I.s1[:, 0] / t, cuts) for t in T]), "bi", "exact")
G = I.F(rule_plans(I)["Fe-SMA top-k, inspect rest +re-insp"], "bi", "exact")
d = json.load(open(os.path.join(OUT, "guide", "ladder_interp.json")))
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.2, 1.3, 0.9]))
a = ax[0]
a.step(Fr[:, 0], Fr[:, 1], where="post", color="k", lw=1.3, label="best-known optimum")
a.plot(FL[:, 0], FL[:, 1], "o", ms=3, mfc="white", color="0.2", label="risk-ladder rule")
a.plot(G[:, 0], G[:, 1], "s-", ms=2.5, lw=0.6, color="0.55", mfc="0.55", label="best top-k rule")
a.set_yscale("log"); a.set_xlim(0, 250); a.set_ylim(1.5e-3, 0.2)
a.set_xlabel("total cost [kEUR]"); a.set_ylabel("P(failure in 15-yr extension)")
a.legend(frameon=False, fontsize=6); a.set_title("(a) A24u", fontsize=8)
b = ax[1]
names = list(d)
y = np.arange(len(names))
b.barh(y - 0.2, [d[n]["ladder_median"] for n in names], height=0.4, color="0.25", label="risk ladder")
b.barh(y + 0.2, [d[n]["family_median"] for n in names], height=0.4, color="0.85", edgecolor="k", lw=0.3, label="best top-k rule")
b.set_yticks(y); b.set_yticklabels([n.replace("A24u|", "") for n in names], fontsize=5)
b.invert_yaxis(); b.axvline(0, color="k", lw=0.5); b.set_xlim(-2, 95)
b.set_xlabel("median extra cost vs optimum [%]"); b.legend(frameon=False, fontsize=6, loc="upper right")
b.set_title("(b) all scenarios", fontsize=8)
c = ax[2]
c.barh(y, [d[n]["kappa"] for n in names], height=0.6, color="0.5")
c.axvline(1, color="k", lw=0.6); c.set_yticks(y); c.set_yticklabels([]); c.invert_yaxis()
c.set_xlabel("max achieved P / target"); c.set_title("(c) calibration", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figs", "guide_ladder.png"), dpi=200)
fig.savefig(os.path.join(OUT, "figs", "guide_ladder.pdf"))
