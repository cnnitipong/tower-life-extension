"""Pilot figure (greyscale): (a) A24 cost vs exact P_sys, optimised front vs rule families;
(b) the optimised plan at P_sys ~ 1 %: option per detail along the tower."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from problem import OUT, Instance
from studies import ref_true_front, rule_plans, cost_at
import rbi

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
I = Instance("A24")
A, F = ref_true_front(I)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
a = ax[0]
o = np.argsort(F[:, 0])
a.step(F[o, 0], F[o, 1], where="post", color="k", lw=1.4, label="optimised (exact front)")
styles = {"insp+HFMI top-k": ("o", "0.55"), "Fe-SMA top-k, HFMI rest": ("s", "0.35"),
          "HFMI top-k, inspect rest": ("^", "0.6"), "insp+Fe-SMA top-k": ("D", "0.15")}
fam = rule_plans(I)
for lab, (mk, c) in styles.items():
    G = I.F(fam[lab], "bi", "exact")
    a.plot(G[:, 0], G[:, 1], mk + "-", ms=2.8, color=c, lw=0.6, mfc="white", label="rule: " + lab)
a.set_yscale("log"); a.set_xlim(0, 300); a.set_ylim(3e-3, 0.2)
a.set_xlabel("total cost incl. lost production [kEUR]"); a.set_ylabel("P(tower fatigue failure in 15-yr extension)")
a.legend(frameon=False, fontsize=6.5); a.set_title("(a) A24: cost vs system risk", fontsize=8)
# (b) plan with P closest to 1 %
k = np.argmin(np.abs(np.log(F[:, 1] / 0.01)))
plan = A[k]
z = np.array([d["z"] for d in I.dets]); p0 = I.s1[:, 0]
b = ax[1]
names = ["none", "inspect", "HFMI", "insp+HFMI", "Fe-SMA", "insp+Fe-SMA"]
greys = ["1.0", "0.85", "0.65", "0.45", "0.25", "0.0"]
for i in range(I.nd):
    b.barh(z[i], p0[i] * 100, height=1.6, color=greys[plan[i]], edgecolor="k", lw=0.4)
for g, n in zip(greys, names):
    b.barh([-10], [0], color=g, edgecolor="k", lw=0.4, label=n)
b.set_ylim(-2, 88); b.set_xlabel("P_f of detail with no action [%]"); b.set_ylabel("height z [m]")
b.legend(frameon=False, fontsize=6.5, loc="upper right")
b.set_title(f"(b) optimised plan: P_sys={F[k,1]*100:.2f}%, {F[k,0]:.0f} kEUR", fontsize=8)
fig.tight_layout()
os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
fig.savefig(os.path.join(OUT, "figs", "pilot_A24.png"), dpi=200)
fig.savefig(os.path.join(OUT, "figs", "pilot_A24.pdf"))
print("plan", [names[x] for x in plan])
