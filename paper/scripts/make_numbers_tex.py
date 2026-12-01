"""Write manuscript/tables/numbers.tex (\\cvdef{key}{value}) and numbers_used.md from data/numbers.json."""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
N = json.load(open(os.path.join(PAPER, "data", "numbers.json")))
OUT = {}
SRC = {}


def put(key, val, src, fmt=None):
    if fmt is not None:
        val = fmt.format(val)
    OUT[key] = str(val)
    SRC[key] = src


def pct(x, d=0):
    return f"{100 * x:.{d}f}"


S = N["single"]
TAG = {"A24u": "A", "W24u": "W", "B24u": "B", "A24L": "L"}
# ---------------------------------------------------------------- model
m = N["model"]
put("fOne", m["f1"], "model: OpenSees first fore-aft frequency", "{:.3f}")
put("sdLnLife", m["sd_ln_life"], "model: calibrated scatter of ln(life)", "{:.2f}")
put("DmaxA", m["D20"]["A"]["D20_max"], "model: D20 governing detail site A", "{:.2f}")
put("DmaxW", m["D20"]["W"]["D20_max"], "model: D20 governing detail site W", "{:.2f}")
put("DmaxB", m["D20"]["B"]["D20_max"], "model: D20 governing detail site B (25 yr)", "{:.2f}")
put("psiCal", m["psi"], "model: calibration factor psi", "{:.3f}")
# ---------------------------------------------------------------- single tower
for inst, t in TAG.items():
    s = S[inst]
    put(f"Pnone{t}", pct(s["P_none"], 1), f"single {inst}: exact P_sys of do-nothing")
    put(f"Pmin{t}", pct(s["Pmin"], 2), f"single {inst}: min P on best-known front")
    put(f"PminNoRe{t}", pct(s["Pmin_noreinsp"], 2), f"single {inst}: min P without re-inspection")
    put(f"costOne{t}", f"{s['cost_at']['0.01']:.0f}", f"single {inst}: cost at P=1% best-known")
    put(f"costHalf{t}", f"{s['cost_at']['0.005']:.0f}", f"single {inst}: cost at P=0.5%")
    put(f"costTwo{t}", f"{s['cost_at']['0.02']:.0f}", f"single {inst}: cost at P=2%")
    c = s["cost_at_noreinsp"]["0.01"]
    put(f"costOneNoRe{t}", f"{c:.0f}" if np.isfinite(c) else "--", f"single {inst}: cost at 1% no re-insp")
    put(f"reinspMed{t}", f"{s['reinsp_saving']['median']:.0f}", f"single {inst}: median re-inspection saving")
    put(f"reinspMax{t}", f"{s['reinsp_saving']['max']:.0f}", f"single {inst}: max re-inspection saving")
    put(f"topThree{t}", pct(s["top3_share"]), f"single {inst}: share of summed detail risk in top 3")
    put(f"topEight{t}", pct(s["top8_share"]), f"single {inst}: share in top 8")
    bf = s["best_family_practical"]
    if bf["median"] is not None:
        put(f"famMed{t}", f"{bf['median']:.0f}", f"single {inst}: best rule family regret P 0.3-2% median")
        put(f"famLo{t}", f"{bf['min']:.0f}", f"single {inst}: best rule family regret min")
        put(f"famHi{t}", f"{bf['max']:.0f}", f"single {inst}: best rule family regret max")
    put(f"famCheap{t}", f"{s['families']['Fe-SMA top-k, inspect rest +re-insp']['cheapest_nonzero']:.0f}",
        f"single {inst}: cheapest non-zero plan of the best family")
    put(f"ladMed{t}", f"{s['ladder']['median']:.1f}", f"single {inst}: ladder regret median vs optimiser front")
    put(f"ladPninety{t}", f"{s['ladder']['p90']:.0f}", f"single {inst}: ladder regret p90")
    put(f"ladKlo{t}", f"{s['ladder_P_over_target']['min']:.1f}", f"single {inst}: ladder achieved P/target min")
    put(f"ladKhi{t}", f"{s['ladder_P_over_target']['max']:.1f}", f"single {inst}: ladder achieved P/target max")
    p = s["plan1"]
    for k in ("none", "inspect_now", "hfmi", "fesma", "reinsp", "reinsp_only"):
        put(f"plan{t}{k.replace('_', '')}", p[k], f"single {inst}: plan at P<=1% count {k}")
    put(f"plan{t}zmax", f"{p['z_max_action']:.0f}", f"single {inst}: plan at 1% highest treated detail [m]")
    put(f"plan{t}cost", f"{p['cost']:.0f}", f"single {inst}: plan at 1% cost")
put("topThreeLo", pct(min(S[i]["top3_share"] for i in TAG)), "single: min top-3 share")
put("topEightLo", pct(min(S[i]["top8_share"] for i in TAG)), "single: min top-8 share")
put("topThreeHi", pct(max(S[i]["top3_share"] for i in TAG)), "single: max top-3 share")
r = [S[i]["reinsp_saving"]["median"] for i in TAG]
put("reinspLo", f"{min(r):.0f}", "single: min median re-inspection saving"); put("reinspHi", f"{max(r):.0f}", "single: max")
fm = [S[i]["best_family_practical"]["median"] for i in ("A24u", "W24u", "A24L")]
put("famMedLo", f"{min(fm):.0f}", "single: best family regret, train instances, min"); put("famMedHi", f"{max(fm):.0f}", "max")
put("PminRatioLo", f"{min(S[i]['Pmin_noreinsp'] / S[i]['Pmin'] for i in TAG):.1f}", "single: Pmin without/with reinsp min")
put("PminRatioHi", f"{max(S[i]['Pmin_noreinsp'] / S[i]['Pmin'] for i in TAG):.1f}", "single: Pmin ratio max")
# ---------------------------------------------------------------- verification
mc = N["mc"]
put("mcMaxZ", f"{max(v['max_abs_z'] for v in mc.values()):.1f}", "MC: max |z| over 32 plans")
put("mcMaxZnoW", f"{max(v['max_abs_z'] for k, v in mc.items() if k != 'W24u'):.1f}", "MC: max |z| without W")
put("mcN", sum(v["n_plans"] for v in mc.values()), "MC: number of plans")
put("mcSurv", f"{min(v['n_surv'] for v in mc.values()) / 1e6:.1f}", "MC: min surviving samples [millions]")
put("mcMaxRelW", pct(mc["W24u"]["max_rel"], 1), "MC: max relative difference case W [%]")
put("mcMaxRel", pct(max(v["max_rel"] for v in mc.values()), 1), "MC: max relative difference [%]")
fid = N["fidelity"]


def fr(form, b, agg):
    vals = [v[form][b]["mean"] for v in fid.values() if b in v[form]]
    return 100 * agg(vals)


put("rTwoLow", f"{fr('R2', 'P[0,0.01)', min):.1f}", "fidelity: R2 mean rel err P<1%, most negative")
put("rTwoLowHi", f"{fr('R2', 'P[0,0.01)', max):.1f}", "fidelity: R2 P<1% least negative")
put("rTwoMid", f"{fr('R2', 'P[0.01,0.03)', min):.1f}", "fidelity: R2 P 1-3% most negative")
put("rTwoMidHi", f"{fr('R2', 'P[0.01,0.03)', max):.1f}", "fidelity: R2 P 1-3% least negative")
put("rOneLow", f"{fr('R1', 'P[0,0.01)', min):.1f}", "fidelity: R1 P<1% min"); put("rOneLowHi", f"{fr('R1', 'P[0,0.01)', max):.1f}", "R1 P<1% max")
put("rOneMid", f"{fr('R1', 'P[0.01,0.03)', min):.1f}", "fidelity: R1 1-3% min"); put("rOneMidHi", f"{fr('R1', 'P[0.01,0.03)', max):.1f}", "R1 1-3% max")
rr = N["r1r2"]
put("corrDecMedHi", f"{max(v['median'] for v in rr.values()):.1f}", "R1 vs R2 decision: max median saving [%]")
put("corrDecMin", f"{min(v['min'] for v in rr.values()):.0f}", "R1 vs R2: min"); put("corrDecMax", f"{max(v['max'] for v in rr.values()):.0f}", "R1 vs R2: max")
u = N["uls"]
put("ulsShareA", pct(u["A24u"]["share_med"]), "ULS share median Kmat100"); put("ulsShareAmax", pct(u["A24u"]["share_max"]), "max")
put("ulsShareL", pct(u["A24L"]["share_med"]), "ULS share median Kmat50"); put("ulsShareLmax", pct(u["A24L"]["share_max"]), "max")
put("ulsUnderA", f"{1 / u['A24u']['under_med']:.2f}", "true/believed median Kmat100")
put("ulsUnderL", f"{1 / u['A24L']['under_med']:.1f}", "true/believed median Kmat50")
put("ulsUnderLmax", f"{1 / u['A24L']['under_min']:.1f}", "true/believed max Kmat50")
put("ulsDecA", f"{u['A24u']['decision_med']:.1f}", "ULS-ignored plans vs ULS-aware front: median |cost diff| Kmat100")
put("ulsDecL", f"{u['A24L']['decision_med']:.1f}", "same Kmat50")
put("ulsCostRatio", f"{S['A24L']['cost_at']['0.01'] / S['A24u']['cost_at']['0.01']:.1f}", "cost at 1% L over A")
# ---------------------------------------------------------------- sensitivity
sn = N["sens"]
rw = sn["rows"]
put("sensN", sn["n_scen"], "sensitivity: number of scenarios")
put("sensNom", f"{sn['nominal_cost1']:.0f}", "sensitivity: nominal cost at 1% (own reference)")
for k, key in (("pod_x0_lo", "podLo"), ("pod_x0_hi", "podHi"), ("c_insp_lo", "inspLo"), ("c_insp_hi", "inspHi"),
               ("pod_b_lo", "slopeLo"), ("pod_b_hi", "slopeHi"), ("c_lp_lo", "lpLo"), ("c_lp_hi", "lpHi"),
               ("T1_lo", "tOneLo"), ("T1_hi", "tOneHi"), ("p_db_hi", "dbHi"), ("c_fes_hi", "fesHi"), ("r_F_hi", "rFHi")):
    put(f"sens{key}", f"{rw[k]['change1']:+.0f}", f"sensitivity {k}: change of cost at 1%")
put("sensReLo", f"{sn['reinsp_range'][0]:.0f}", "sensitivity: re-inspection value min"); put("sensReHi", f"{sn['reinsp_range'][1]:.0f}", "max")
put("sensCostRegret", f"{sn['cost_regret_max']:.1f}", "sensitivity: max regret at 1% of nominal plan, cost parameters")
put("sensRegretTOne", f"{rw['T1_hi']['regret_at1']:.0f}", "sensitivity: regret at 1% if re-inspection at 10 yr")
put("sensRegretPod", f"{rw['pod_x0_hi']['regret_at1']:.1f}", "sensitivity: regret at 1% POD a50 1.6")
put("sensRegretRF", f"{rw['r_F_hi']['regret_at1']:.0f}", "sensitivity: regret at 1% Fe-SMA factor 0.75")
sr = N["scen_rules"]
put("ladScenMed", f"{sr['ladder_med_of_med']:.1f}", "scenarios: ladder median of medians")
put("ladScenLo", f"{sr['ladder_min']:.1f}", "scenarios: ladder median min"); put("ladScenHi", f"{sr['ladder_max']:.1f}", "max")
put("famScenLo", f"{sr['family_min']:.0f}", "scenarios: best family min"); put("famScenHi", f"{sr['family_max']:.0f}", "max")
put("famScenMed", f"{sr['family_med']:.0f}", "scenarios: best family median")
R = sr["rows"]
put("kapPodTwo", f"{R['A24u|pod_x0=2']['kappa_max']:.1f}", "ladder max P/target a50=2")
put("kapPodThree", f"{R['A24u|pod_x0=3']['kappa_max']:.1f}", "ladder max P/target a50=3")
put("ladPodTwo", f"{R['A24u|pod_x0=2']['ladder_med']:.1f}", "ladder regret a50=2"); put("ladPodThree", f"{R['A24u|pod_x0=3']['ladder_med']:.1f}", "a50=3")
# ---------------------------------------------------------------- POD
pd_ = N["pod"]
for k, t in (("0.4", "Four"), ("0.8", "Eight"), ("1.6", "Sixteen"), ("2", "Two"), ("3", "Three")):
    put(f"pod{t}cost", f"{pd_[k]['c1']:.0f}", f"POD a50={k}: cost at 1%")
    put(f"pod{t}chg", f"{pd_[k]['change1']:+.0f}", f"POD a50={k}: change vs 0.8")
    put(f"pod{t}Pmin", pct(pd_[k]["Pmin"], 2), f"POD a50={k}: Pmin")
# ---------------------------------------------------------------- v3 timing
v3 = N["v3"]
T75 = [v["fixed_vs_free"]["T7.5"] for v in v3.values()]; T10 = [v["fixed_vs_free"]["T10"] for v in v3.values()]
put("tSevenLo", f"{min(T75):.0f}", "v3: T7.5 extra min"); put("tSevenHi", f"{max(T75):.0f}", "v3: T7.5 extra max")
put("tTenLo", f"{min(T10):.0f}", "v3: T10 extra min"); put("tTenHi", f"{max(T10):.0f}", "v3: T10 extra max")
put("choiceMedHi", f"{max(v['choice_med'] for v in v3.values()):.0f}", "v3: max over inst of median value of per-detail timing")
put("choiceMaxLo", f"{min(v['choice_max'] for v in v3.values()):.0f}", "v3: max value of per-detail timing, min over inst")
put("choiceMaxHi", f"{max(v['choice_max'] for v in v3.values()):.0f}", "max over inst")
fn = [v["free_vs_none"] for v in v3.values()]
put("freeNoneLo", f"{min(fn):.0f}", "v3: free vs none min"); put("freeNoneHi", f"{max(fn):.0f}", "max")
sm = [v["share_multi"] for v in v3.values()]
put("multiLo", pct(min(sm)), "v3: share of front plans with >=2 times min"); put("multiHi", pct(max(sm)), "max")
for k, t in (("A24t", "A"), ("W24t", "W"), ("B24t", "B"), ("A24Lt", "L")):
    for s_, ts in (("free", "Free"), ("T5", "Five"), ("T7.5", "Seven"), ("T10", "Ten"), ("none", "None")):
        c = v3[k]["cost1"][s_]
        put(f"vt{t}{ts}", f"{c:.0f}" if np.isfinite(c) else "--", f"v3 {k}: cost at 1% set {s_}")
# ---------------------------------------------------------------- benchmark
B = N["bench"]
for inst, t in (("A8u", "Aeight"), ("A24u", "A"), ("W24u", "W"), ("B24u", "B"), ("A24L", "L"), ("A24t", "T")):
    for mth, mt in (("W", "W"), ("PBI", "PBI"), ("NSGA", "NSGA"), ("NSGA10", "NSGAten")):
        put(f"hv{t}{mt}", f"{B[inst][mth]['HV']:.4f}", f"bench {inst} {mth}: HV ratio median")
        put(f"tm{t}{mt}", f"{B[inst][mth]['t']:.1f}" if B[inst][mth]['t'] < 100 else f"{B[inst][mth]['t']:.0f}",
            f"bench {inst} {mth}: time median [s]")
        if B[inst][mth]["HVeng"] is not None:
            put(f"hve{t}{mt}", f"{B[inst][mth]['HVeng']:.4f}", f"bench {inst} {mth}: engineering HV")
tW = [B[i]["W"]["t"] for i in ("A24u", "W24u", "B24u", "A24L")]
put("tWLo", f"{min(tW):.1f}", "bench: W time min"); put("tWHi", f"{max(tW):.1f}", "bench: W time max")
# ---------------------------------------------------------------- farm
for f, t in (("F30", "T"), ("F12", "D")):
    F = N["farm"][f]
    put(f"f{t}n", F["n_towers"], f"farm {f}: towers"); put(f"f{t}vars", f"{F['n_vars']:,}".replace(",", "{,}"), f"farm {f}: binaries")
    put(f"f{t}cls", F["n_classes"], f"farm {f}: classes"); put(f"f{t}low", F["n_low"], f"farm {f}: low-toughness towers")
    put(f"f{t}ENnone", f"{F['EN_none']:.2f}", f"farm {f}: E[N] no action"); put(f"f{t}Panynone", pct(F["Pany_none"], 0), "P(any) no action")
    for k, kk in (("0.1", "a"), ("0.3", "b"), ("1", "c")):
        put(f"f{t}cost{kk}", f"{F['opt_cost_at'][k]:.0f}", f"farm {f}: optimum cost at E[N]={k}")
    for lab, kk in (("uniform reliability target", "Uni"), ("tower-by-tower (own mobilisation)", "Alone"),
                    ("same plan everywhere", "Same"), ("best rule on every tower", "Rule")):
        b = F["baselines"][lab]
        put(f"f{t}sv{kk}", f"{b['med']:.0f}", f"farm {f}: median saving vs {lab}")
        put(f"f{t}sv{kk}Lo", f"{b['lo']:.0f}", "min"); put(f"f{t}sv{kk}Hi", f"{b['hi']:.0f}", "max")
    a = F["alloc"]
    put(f"f{t}acost", f"{a['cost']:.0f}", f"farm {f}: optimum cost at E[N]=0.3"); put(f"f{t}aucost", f"{a['ucost']:.0f}", "uniform cost")
    put(f"f{t}PtLo", f"{100 * a['Pt_min']:.1f}", "tower P min at E[N]=0.3"); put(f"f{t}PtHi", f"{100 * a['Pt_max']:.1f}", "max")
    put(f"f{t}PuLo", f"{100 * a['Pu_min']:.1f}", "uniform tower P min"); put(f"f{t}PuHi", f"{100 * a['Pu_max']:.1f}", "max")
    if a["Pt_lowwake"] is not None:
        put(f"f{t}PtLW", f"{100 * a['Pt_lowwake']:.1f}", "mean tower P, low wake normal steel")
    put(f"f{t}PtHW", f"{100 * a['Pt_highwake']:.1f}", "mean tower P, high wake normal steel")
    put(f"f{t}PtLT", f"{100 * a['Pt_low_tough']:.1f}", "mean tower P, low toughness")
    put(f"f{t}PanyB", pct(F["Pany_at_EN03"], 0), f"farm {f}: P(any) at E[N]=0.3"); put(f"f{t}PanyA", pct(F["Pany_at_EN01"], 1), "at 0.1")
    put(f"f{t}refpts", F["ref_points"], "farm reference points"); put(f"f{t}refshare", pct(F["ref_share"]), "ref share of union")
    put(f"f{t}reftime", f"{F['ref_time']:.0f}", "farm MCKP time [s]")
    put(f"f{t}multLo", f"{F['mult_min']:.2f}", "wake multiplier min")
    sv = F["solvers"]
    for mth, mt in (("W", "W"), ("PBI", "PBI"), ("NSGA", "NSGA"), ("NSGA10", "NSGAten")):
        put(f"f{t}hv{mt}", f"{sv[mth]['HV_med']:.4f}" if sv[mth]['HV_med'] > 0.99 else f"{sv[mth]['HV_med']:.3f}", f"farm {f} {mth}: HV")
        put(f"f{t}gap{mt}", f"{sv[mth]['gap_med']:.1f}" if sv[mth]['gap_med'] < 10 else f"{sv[mth]['gap_med']:.0f}", f"farm {f} {mth}: cost gap median [%]")
        put(f"f{t}cov{mt}", pct(sv[mth]["coverage_med"]), f"farm {f} {mth}: coverage")
        put(f"f{t}t{mt}", f"{sv[mth]['time_med']:.0f}", f"farm {f} {mth}: time [s]")
        g3 = sv[mth]['eng_gap_at_EN']['0.3']['med']
        put(f"f{t}engB{mt}", f"{g3:.1f}" if g3 < 10 else f"{g3:.0f}", f"farm {f} {mth}: exact E[N] gap at 0.3")
        put(f"f{t}eng{mt}", f"{sv[mth]['eng_gap_at_EN']['0.1']['med']:.1f}" if sv[mth]['eng_gap_at_EN']['0.1']['med'] < 10
            else f"{sv[mth]['eng_gap_at_EN']['0.1']['med']:.0f}", f"farm {f} {mth}: exact E[N] gap at 0.1")
import pickle
_fd = pickle.load(open(os.path.join(PAPER, "data", "farm_fig.pkl"), "rb"))["F30"]
_n = ~_fd["low"]
put("fTPnoneWorst", f"{100 * _fd['P_farm'][_n].max():.1f}", "farm F30: no-action P of the most loaded normal tower, farm posterior")
put("fTPnoneWorstAlone", f"{100 * _fd['P_alone'][_n].max():.1f}", "same tower, posterior of the tower alone")
_S30 = json.load(open(os.path.join(os.path.dirname(PAPER), "results", "ideaA", "farm", "F30_summary.json")))
_pt = np.array(_S30["alloc_EN03"]["P_tower"]); _m = np.array(_S30["alloc_EN03"]["mult"]); _lw = np.array(_S30["alloc_EN03"]["low"])
_sel = (~_lw) & (_m < 0.86)
put("fTPtLWlo", f"{100 * _pt[_sel].min():.1f}", "tower P at E[N]=0.3, normal towers with multiplier < 0.86, min")
put("fTPtLWhi", f"{100 * _pt[_sel].max():.1f}", "same, max")
put("fTmultWorstCls", f"{max(c['mult'] for c in _S30['classes'] if not c['low_toughness']):.2f}", "mean multiplier of the most loaded normal class")
_FP = json.load(open(os.path.join(PAPER, "data", "farm_plans.json")))["F30"]
_A3 = np.array(_FP["plans"]["opt03"]["A"])
put("fTbaseInsp", int((_A3[:, 0] % 6 > 0).sum()), "farm F30 plan at E[N]=0.3: towers whose base flange is inspected")
put("fTfesTowers", int(np.isin(_A3 % 6, (4, 5)).any(1).sum()), "farm F30 plan at E[N]=0.3: towers with a patch")
_SH = json.load(open(os.path.join(PAPER, "data", "shell_scf.json")))
_r = _SH["runs"]
put("shCheck", f"{_SH['check']:.3f}", "shell model without door: membrane stress / beam theory")
put("shFrMax", f"{_r['framed_ds0.006']['hotspot_max']:.2f}", "shell: hot-spot SCF max around framed opening, finest mesh")
put("shFrMid", f"{_r['framed_ds0.006']['midside']:.2f}", "shell: hot-spot SCF at mid-side, framed")
put("shUnMax", f"{_r['unframed_ds0.006']['hotspot_max']:.2f}", "shell: hot-spot SCF max, unframed")
put("shUnMid", f"{_r['unframed_ds0.006']['midside']:.2f}", "shell: hot-spot SCF at mid-side, unframed")
put("shRatio", f"{100 * (_r['framed_ds0.006']['hotspot_max'] / 1.6 - 1):.0f}", "shell framed max over assumed 1.6, percent above")
put("shNel", f"{_r['framed_ds0.006']['n_el']:,}".replace(",", "{,}"), "shell: elements of finest mesh")
put("shConv", f"{100 * abs(_r['framed_ds0.006']['hotspot_max'] / _r['framed_ds0.01']['hotspot_max'] - 1):.1f}", "shell: change of framed max between two finest meshes [%]")
put("fDlowN", N["farm"]["F12"]["n_low"], "farm F12 low-toughness towers")
put("ladKloB", f"{S['B24u']['ladder_P_over_target']['min']:.1f}", "ladder P/target min case B")
put("fidSpear", f"{min(min(v['R2']['spearman'], v['R1']['spearman']) for v in fid.values()):.4f}", "min Spearman R1/R2 vs exact on fronts")
put("ladMaxA", f"{S['A24u']['ladder']['max']:.0f}", "ladder max regret A"); put("ladMaxL", f"{S['A24L']['ladder']['max']:.0f}", "ladder max regret L")
put("farmMCPU", "5.2", "farm F30 per-class MILP CPU hours (log sum, run_farm logs)")
put("farmMCPUD", "1.7", "farm F12 per-class MILP CPU hours")

# ---------------------------------------------------------------- reviewer scenarios
_RV = os.path.join(os.path.dirname(PAPER), "results", "ideaA", "review")
RN = json.load(open(os.path.join(PAPER, "data", "review_numbers.json")))
MI = json.load(open(os.path.join(_RV, "misc.json")))
LT = json.load(open(os.path.join(_RV, "ladder_test.json")))
LO = json.load(open(os.path.join(_RV, "ladder_loco.json")))
RVTAG = {"A24u|scf_door=1.88": "ScfA", "A24u|scf_door_fix=1.88": "ScfFix", "A24u|scf_door_fix=2.93": "ScfUn",
         "W24u|scf_door=1.88": "ScfW", "A24L|scf_door=1.88": "ScfL", "A24u|door_ang=290": "Door",
         "A24u|sig_res_aw=355|sig_res_hfmi=355": "Res", "A24L|sig_res_aw=355|sig_res_hfmi=355": "ResL",
         "A24u|a_H=0.5|r_H=0.85": "Hfmi", "A24u|T1=2.5": "Tq", "A24u|T1=3.75": "Th"}


def kc(x, d=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


for sc, t in RVTAG.items():
    r = RN[sc]
    put(f"rvPnone{t}", pct(r["P_none"], 1), f"review {sc}: P_sys no action [%]")
    put(f"rvPmin{t}", pct(r["Pmin"], 2), f"review {sc}: lowest P_sys [%]")
    put(f"rvPminNR{t}", pct(r["Pmin_noreinsp"], 2), f"review {sc}: lowest P_sys without re-inspection [%]")
    put(f"rvCost{t}", kc(r["cost_at"]["0.01"]), f"review {sc}: cost at 1 % [kEUR]")
    put(f"rvCostNR{t}", kc(r["cost_at_noreinsp"]["0.01"]), f"review {sc}: cost at 1 % without re-inspection")
    put(f"rvCostTwo{t}", kc(r["cost_at"]["0.02"]), f"review {sc}: cost at 2 % [kEUR]")
    m = r["reinsp_saving"]["median"]
    put(f"rvRe{t}", kc(m, 0), f"review {sc}: median re-inspection saving [%]")
    put(f"rvTop{t}", pct(r["top3_share"], 0), f"review {sc}: top-3 share of summed detail risk [%]")
    p1 = r["plan1"]
    put(f"rvFes{t}", p1["fesma"], f"review {sc}: Fe-SMA patches in the 1 % plan")
    put(f"rvHfmi{t}", p1["hfmi"], f"review {sc}: HFMI in the 1 % plan")
    put(f"rvNone{t}", p1["none"], f"review {sc}: untouched details in the 1 % plan")
    lp = r["ladder_P_over_target"]
    put(f"rvLadLo{t}", f"{lp['min']:.1f}", f"review {sc}: ladder P/target min")
    put(f"rvLadHi{t}", f"{lp['max']:.1f}", f"review {sc}: ladder P/target max")
    if sc in LT and LT[sc]["median"] == LT[sc]["median"]:
        put(f"rvLtMed{t}", f"{LT[sc]['median']:.0f}", f"review ladder test {sc}: median regret, equal achieved P [%]")
        put(f"rvLtP{t}", pct(LT[sc]["at1_P"], 2), f"review ladder test {sc}: P of ladder at target 0.5 % [%]")
nf = RN["A24u|nofes"]
put("rvNoFesPmin", pct(nf["nofes"]["Pmin"], 1), "review no Fe-SMA case A: lowest P_sys [%]")
put("rvNoFesPminNR", pct(nf["nofes_noreinsp"]["Pmin"], 1), "review no Fe-SMA, no re-inspection: lowest P_sys [%]")
put("rvNoFesCostTwo", f"{nf['nofes']['cost_at']['0.02']:.1f}", "review no Fe-SMA: cost at 2 %")
put("rvNoFesRe", f"{nf['reinsp_saving']['median']:.0f}", "review no Fe-SMA: median re-inspection saving")
put("costTwoA", f"{S['A24u']['cost_at']['0.02']:.1f}", "single A: cost at 2 %")
put("costHalfA", f"{S['A24u']['cost_at']['0.005']:.0f}", "single A: cost at 0.5 %")
# baselines
BL = MI["baseline"]
e1 = [BL[i]["doors+flanges now and mid-term"]["extra_pct"] for i in BL]
e2 = [BL[i]["all welds now and mid-term"]["extra_pct"] for i in BL]
e0 = [BL[i][k]["extra_pct"] for i in BL for k in ("doors+flanges now", "all welds now")]
put("blDfLo", f"{min(e1):.0f}", "baseline doors+flanges now+mid-term: min extra cost [%]")
put("blDfHi", f"{max(e1):.0f}", "baseline doors+flanges now+mid-term: max extra cost [%]")
put("blAllLo", f"{min(e2):.0f}", "baseline all welds now+mid-term: min extra cost [%]")
put("blAllHi", f"{max(e2):.0f}", "baseline all welds now+mid-term: max extra cost [%]")
put("blNowLo", f"{min(e0):.0f}", "baselines without mid-term visit: min extra [%]")
put("blNowHi", f"{max(e0):.0f}", "baselines without mid-term visit: max extra [%]")
put("blAllCostA", f"{BL['A24u']['all welds now and mid-term']['cost']:.0f}", "baseline all welds now+mid-term cost [kEUR]")
put("blAllPA", pct(BL['A24u']['all welds now and mid-term']['P'], 1), "baseline all welds now+mid-term P case A [%]")
# expected total cost
ET = MI["etc"]
for cf, t in (("2000", "Two"), ("5000", "Five")):
    ps = [ET[i][cf]["P"] for i in ET]
    put(f"etc{t}Lo", pct(min(ps), 1), f"ETC optimum, Cf={cf} kEUR: min P over cases [%]")
    put(f"etc{t}Hi", pct(max(ps), 1), f"ETC optimum, Cf={cf} kEUR: max P over cases [%]")
# hazard
HZ = MI["hazard"]
hp = np.diff(np.r_[0, HZ["plan1"]]) / 2.5
put("hzAvg", f"{HZ['plan1'][-1] / 15 * 1e4:.1f}", "1 % plan, average annual failure rate x1e4")
put("hzMax", f"{hp.max() * 1e4:.0f}", "1 % plan, max annual rate over 2.5-yr steps x1e4")
put("hzAfter", f"{hp[3] * 1e4:.1f}", "1 % plan, annual rate 7.5-10 yr x1e4")
# ladder leave-one-out
hm = [LO[i]["held"]["median"] for i in LO]
put("locoLo", f"{min(hm):.0f}", "ladder LOCO held-out median regret min [%]")
put("locoHi", f"{max(hm):.0f}", "ladder LOCO held-out median regret max [%]")
lt = [LT[k]["median"] for k in LT if LT[k]["median"] == LT[k]["median"]]
put("ltLo", f"{min(lt):.0f}", "ladder test on reviewer scenarios: min median regret [%]")
ap = [LT[k]["at1_P"] for k in LT if LT[k]["median"] == LT[k]["median"]]
put("ltPLo", pct(min(ap), 2), "ladder at target 1 %, reviewer scenarios: min achieved P [%]")
put("ltPHi", pct(max(ap), 2), "ladder at target 1 %, reviewer scenarios: max achieved P [%]")
put("ltHi", f"{max(lt):.0f}", "ladder test on reviewer scenarios: max median regret [%]")

# ---------------------------------------------------------------- solver / farm review (results/ideaA/review_solvers)
SV = json.load(open(os.path.join(os.path.dirname(PAPER), "results", "ideaA", "review_solvers", "summary.json")))
t3 = SV["task3_F30"]["summary"]
put("svWlongGap", f"{t3['W88']['gapq_med']['med']:.2f}", "W-QUBO at PBI wall time, F30: median gap in R2 [%]")
put("svWlongEng", f"{t3['W88']['gapx@0.3']['med']:.1f}", "W-QUBO at PBI wall time, F30: exact gap at E[N]=0.3 [%]")
put("svPBIEng", f"{t3['PBI']['gapx@0.3']['med']:.1f}", "PBI-QUBO F30: exact gap at E[N]=0.3 [%]")
t2 = SV["task2_F30"]["summary"]
put("svNsgaArch", f"{t2['NSGA10_arch_archive']['gapx@0.3']['med']:.0f}", "NSGA-II 10x budget with archive, F30: exact gap at 0.3 [%]")
put("svNsgaArchQ", f"{t2['NSGA10_arch_archive']['gapq_med']['med']:.0f}", "NSGA-II 10x with archive, F30: median R2 gap [%]")
put("svNsgaSeed", f"{t2['NSGA10_seed_archive']['gapx@0.3']['med']:.1f}", "NSGA-II seeded with rule plans + archive: exact gap at 0.3 [%]")
put("svNsgaPop", f"{t2['NSGA10']['gapx@0.3']['med']:.0f}", "NSGA-II 10x final population: exact gap at 0.3 [%]")
t4 = SV["task4_penalty_A24u"]
put("svPenHV", f"{min(t4[k]['HV_raw_feasible_only'] for k in ('penalty_P0.5x','penalty_P1x','penalty_P2x')):.2f}", "penalty-only one-hot: min HV ratio")
put("svPenHVhi", f"{max(t4[k]['HV_raw_feasible_only'] for k in ('penalty_P0.5x','penalty_P1x','penalty_P2x')):.2f}", "penalty-only one-hot: max HV ratio")
put("svNatHV", f"{t4['native_P1x']['HV_raw_feasible_only']:.2f}", "native one-hot moves: HV ratio")
t5 = SV["task5_F30"]
put("svLimPrem", f"{t5['a_per_tower_limit']['0.01']['premium_pct']:.1f}", "F30 every tower P_t<=1 %: premium over farm optimum at same E[N] [%]")
put("svLimPremD", f"{SV['task5_F12']['a_per_tower_limit']['0.01']['premium_pct']:.1f}", "F12 every tower P_t<=1 %: premium [%]")
pr = [v["premium_pct"] for v in t5["a_per_tower_limit"].values()]
put("svLimLo", f"{min(pr):.1f}", "F30 per-tower limit premium min over limits [%]"); put("svLimHi", f"{max(pr):.0f}", "max")
bm = t5["b_saving_decomposition"]
put("svOwnSave", f"{bm['mob_x1']['EN0.3']['saving_total_pct_of_C1']:.0f}", "F30 E[N]=0.3: saving vs towers paying own crews [%]")
put("svOwnMob", f"{bm['mob_x1']['EN0.3']['share_mobilisation_pct']:.0f}", "share of that saving from shared mobilisation [%]")
put("svNoMob", f"{bm['mob_x0']['EN0.3']['saving_total_pct_of_C1']:.0f}", "saving with zero mobilisation charges [%]")
ag = t5["c_low_toughness_placement"]["aggregate"]["EN0.3"]
put("svPlLo", f"{ag['saving_pct_min']:.0f}", "20 low-toughness layouts: min saving vs own crews [%]")
put("svPlHi", f"{ag['saving_pct_max']:.0f}", "max")

with open(os.path.join(PAPER, "manuscript", "tables", "numbers.tex"), "w") as f:
    f.write("% generated by scripts/make_numbers_tex.py from data/numbers.json; do not edit\n")
    for k, v in OUT.items():
        f.write(f"\\cvdef{{{k}}}{{{v}}}\n")
with open(os.path.join(PAPER, "numbers_used.md"), "w") as f:
    f.write("# Numbers used in the manuscript\n\nGenerated by `scripts/make_numbers_tex.py`; source `data/numbers.json` "
            "(written by `scripts/paper_numbers.py`).\n\n| macro | value | source |\n|---|---|---|\n")
    for k, v in OUT.items():
        f.write(f"| `\\cv{{{k}}}` | {v} | {SRC[k]} |\n")
print(len(OUT), "macros")
