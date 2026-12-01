"""v2 figure (greyscale): ULS + mid-term re-inspection.
(a) A24u: exact fronts with / without the re-inspection option, best rule family
(b) A24L (K_mat 50): ULS-aware front; ULS-ignoring plans judged with ULS and as they believe
(c) A24u optimised plan at P_sys ~ 1 %: action now (grey) and re-inspection at 7.5 yr (hatch)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from problem import OUT, Instance
from mooce.pareto import nd_mask
from studies import rule_plans, cost_at

plt.rcParams.update({"font.size": 8, "font.family": "serif", "hatch.linewidth": 0.5})


def front(I, fn):
    F = I.F(np.load(os.path.join(OUT, fn))["A"], "bi", "exact")
    A = np.load(os.path.join(OUT, fn))["A"]
    m = nd_mask(F); o = np.argsort(F[m, 0])
    return A[m][o], F[m][o]


fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.9]))
# (a)
I = Instance("A24u")
Aa, Fa = front(I, "A24u_milp_bi.npz")
_, Fn = front(I, "A24u_milp_bi_noreinsp.npz")
a = ax[0]
a.step(Fa[:, 0], Fa[:, 1], where="post", color="k", lw=1.4, label="optimised, with re-inspection")
a.step(Fn[:, 0], Fn[:, 1], where="post", color="0.5", lw=1.2, ls="--", label="optimised, no re-inspection")
fam = rule_plans(I)
G = I.F(fam["Fe-SMA top-k, inspect rest +re-insp"], "bi", "exact")
a.plot(G[:, 0], G[:, 1], "s-", ms=2.6, color="0.35", lw=0.6, mfc="white", label="best rule: Fe-SMA top-k,\ninspect rest, re-inspect")
a.set_yscale("log"); a.set_xlim(0, 300); a.set_ylim(1.5e-3, 0.2)
a.set_xlabel("total cost [kEUR]"); a.set_ylabel("P(failure in 15-yr extension)")
a.legend(frameon=False, fontsize=6); a.set_title("(a) A24u: value of re-inspection", fontsize=8)
for p in (0.005, 0.01, 0.03):
    print(f"A24u P={p}: with {cost_at(Fa, p):.1f} no-reinsp {cost_at(Fn, p):.1f} rule {cost_at(G[nd_mask(G)], p):.1f}")
# (b)
IL, In = Instance("A24L"), Instance("A24n")
_, FL = front(IL, "A24L_milp_bi.npz")
Aoff = np.load(os.path.join(OUT, "A24n_milp_bi.npz"))["A"]
Ftrue = IL.F(Aoff, "bi", "exact"); Fbel = In.F(Aoff, "bi", "exact")
o = np.argsort(Fbel[:, 0])
b = ax[1]
b.step(FL[:, 0], FL[:, 1], where="post", color="k", lw=1.4, label="ULS-aware optimum (true P)")
b.plot(Ftrue[o, 0], Ftrue[o, 1], "o", ms=2.4, color="0.4", mfc="white", label="ULS-ignoring plans, true P")
b.step(Fbel[o, 0], Fbel[o, 1], where="post", color="0.55", lw=1.0, ls=":", label="ULS-ignoring plans, believed P")
b.set_yscale("log"); b.set_xlim(0, 300); b.set_ylim(1.5e-3, 0.3)
b.set_xlabel("total cost [kEUR]")
b.legend(frameon=False, fontsize=6); b.set_title(r"(b) A24L ($K_{mat}$=50): effect of ULS", fontsize=8)
_, Fnn = front(In, "A24n_milp_bi.npz")
for p in (0.005, 0.01, 0.03):
    print(f"P={p}: cost A24L true front {cost_at(FL, p):.1f}, A24n (ULS ignored, believed) {cost_at(Fnn, p):.1f}, "
          f"ULS-ignoring plans judged true {cost_at(Ftrue[nd_mask(Ftrue)], p):.1f}")
# (c)
k = np.argmin(np.abs(np.log(Fa[:, 1] / 0.01)))
plan = Aa[k]
z = np.array([d["z"] for d in I.dets]); p0 = I.s1[:, 0]
greys = ["1.0", "0.85", "0.65", "0.45", "0.25", "0.0"]
names = ["none", "inspect", "HFMI", "insp+HFMI", "Fe-SMA", "insp+Fe-SMA"]
c = ax[2]
for i in range(I.nd):
    bnow, r = plan[i] % 6, plan[i] // 6
    c.barh(z[i], p0[i] * 100, height=1.6, color=greys[bnow], edgecolor="k", lw=0.4,
           hatch="////" if r else None)
for g, n in zip(greys, names):
    c.barh([-10], [0], color=g, edgecolor="k", lw=0.4, label=n)
c.barh([-10], [0], color="1.0", edgecolor="k", lw=0.4, hatch="////", label="+ re-inspect 7.5 yr")
c.set_ylim(-2, 88); c.set_xlabel("P_f, no action [%]"); c.set_ylabel("height z [m]")
c.legend(frameon=False, fontsize=5.5, loc="upper right")
c.set_title(f"(c) plan: P={Fa[k,1]*100:.2f}%, {Fa[k,0]:.0f} kEUR", fontsize=8)
print("plan", [(names[x % 6] + ("+R" if x >= 6 else "")) for x in plan])
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figs", "pilot_v2.png"), dpi=200)
fig.savefig(os.path.join(OUT, "figs", "pilot_v2.pdf"))
