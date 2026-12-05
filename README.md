<p align="center"><img src="docs/figures/concept.png" width="88%" alt="aging farm, 24 welded details, one option per detail, cost against risk"></p>

<h1 align="center">tower-life-extension</h1>
<p align="center"><b>Inspect widely, strengthen little, come back: cost–risk optimization of inspection and retrofit for aging wind turbine towers and farms</b></p>

<p align="center">
<a href="https://nitipong.com/tower-life-extension"><img src="https://img.shields.io/badge/live%20demo-nitipong.com-DE5C8E" alt="live demo"></a>
<img src="https://img.shields.io/badge/python-3.14-141414" alt="python">
<img src="https://img.shields.io/badge/OpenSees-beam%20%2B%20shell-6b6b6b" alt="OpenSees">
<img src="https://img.shields.io/badge/license-MIT-141414" alt="MIT">
<a href="https://github.com/cnnitipong/tower-life-extension/actions"><img src="https://github.com/cnnitipong/tower-life-extension/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
</p>

<p align="center"><a href="https://nitipong.com/tower-life-extension">Interactive tool</a> · <a href="#quick-start">Quick start</a> · <a href="#how-it-works">How it works</a> · <a href="#results">Results</a> · <a href="#citation">Citation</a></p>

---

## Contents
1. [Why](#why)
2. [Quick start](#quick-start)
3. [How it works](#how-it-works)
4. [Results](#results)
5. [Interactive web tool](#interactive-web-tool)
6. [Practical guidance](#practical-guidance)
7. [Repository](#repository)
8. [Citation](#citation)

## Why

Thousands of onshore wind turbines have passed their 20-year design life. Keeping the steel tower in service means deciding which welds to inspect, treat or strengthen, and when to come back. This code turns that decision into a cost-risk optimization for one tower and for a whole farm.

| Question | Answer from the paper |
|---|---|
| Where is the risk? | The two door edges and the base flange carry 63 to 77 % of it, in the same order on every site, and over 90 % if the door governed the design |
| What saves most? | One mid-term re-inspection campaign: 29 to 39 % lower cost at equal risk |
| How good are simple rules? | Routine treatment of doors and flanges or of all welds costs 59 to 212 % more at equal risk; a risk-ladder rule stays within a median of 10 % on held-out cases |
| What about a farm? | Planning all 30 towers together saves about 11 % (35 % if towers would pay their own crews) and leaves lightly loaded towers safer |
| Do QUBO annealers help? | Not for one tower (exact MILP is best), but on the 8,913-variable farm they come within 1 % of the best-known front, while NSGA-II stays 18 to 35 % off even with ten times the budget |

## Quick start

```bash
git clone https://github.com/cnnitipong/tower-life-extension
cd tower-life-extension
pip install -r requirements.txt
```

```python
import sys; sys.path[:0] = ["ideaA_lte", "."]
from problem import Instance
from guide import ladder

I = Instance("A24u")                                   # site A, 20-year-old NREL 5-MW tower
plan = ladder(I.s1[:, 0] / 0.005, (3, 1.5, 0.2, 0.05))   # risk ladder, target 1 % halved
cost, p_sys = I.F(plan[None], "bi", "exact")[0]
print(f"{cost:.1f} kEUR, P_sys = {100 * p_sys:.2f} %")
```

The probability tables are built on first use (a few minutes) and cached in `results/ideaA/`.

## How it works

```mermaid
flowchart LR
  A[OpenSees beam model<br/>modes, transfer] --> B[spectral fatigue<br/>Kaimal, Dirlik, wind rose]
  S[OpenSees shell model<br/>door opening SCF] --> B
  B --> C[fracture mechanics<br/>Paris law, POD, survival]
  C --> D[storm fracture<br/>BS 7910 FAD]
  D --> E[tables p_i a given U,G]
  E --> F[exact system risk]
  E --> G[quadratic risk R2<br/>+ costs = QUBO]
  G --> H[W-QUBO, PBI-QUBO,<br/>exact MILP, NSGA-II]
  H --> I[cost-risk fronts,<br/>plans, ladder rule]
  F --> I
```

1. **Loads.** `ideaA_lte/tower.py` builds the tower in OpenSees and computes the annual fatigue demand of 24 welded details in the frequency domain.
2. **Door detail.** `ideaA_lte/shell_door.py` models the lower 14 m with shell elements and a door opening, and returns the hot-spot stress concentration (1.9 with a flat-bar frame, 2.9 without). `review_*.py` and `run_review.sh` recompute the fronts for this and other alternative assumptions.
3. **Failure probabilities.** `rbi.py` and `rbi2.py` integrate crack growth with inspection, HFMI, Fe-SMA patches, mid-term re-inspection and storm fracture, conditioned on past survival. The system risk is

   $$P_{sys} = \sum_k w_k \Big[1 - \prod_i \big(1 - p_i(a_i \mid U_k, G_k)\big)\Big]$$

4. **QUBO.** `problem.py` writes cost and the second-order risk

   $$R_2(\mathbf{x}) = \sum_{i,a} \bar p_{ia} x_{ia} - \sum_{i<j}\sum_{a,b} \bar p_{ia,jb}\, x_{ia}x_{jb}$$

   as quadratic models; `mooce/` holds the annealers (dense, and sparse plus low-rank for farms) and the W- and PBI-QUBO scalarizations.
5. **References.** `exact.py` computes exact epsilon-constraint fronts with HiGHS; `farm_opt.py` builds the farm QUBO, its decomposition reference and the baselines.

<p align="center"><img src="docs/figures/shell_c_framed.png" width="40%"> <img src="docs/figures/shell_d_profile.png" width="44%"></p>

## Results

<p align="center"><img src="docs/figures/fig05_a.png" width="44%"> <img src="docs/figures/fig08_b.png" width="44%"></p>
<p align="center"><img src="docs/figures/farm_map_opt.png" width="40%"> <img src="docs/figures/farm_plan_matrix.png" width="52%"></p>

All numbers of the paper are regenerated by

```bash
python paper/scripts/paper_numbers.py && python paper/scripts/make_numbers_tex.py
python paper/scripts/fig_results.py && python paper/scripts/fig_fem.py && python paper/scripts/fig_shell.py
```

from the saved fronts and runs in `results/ideaA/`. The long computations (exact fronts, benchmark runs, farm runs) are in `ideaA_lte/run_*.sh`.

## Interactive web tool

<https://nitipong.com/tower-life-extension> runs the risk model in the browser: choose a site and a target, see the ladder plan, change any weld, and get the exact system risk and the cost; a farm view shows the 30-tower plans. The page is `web/index.html`, built by `web/build_data.py` and `web/build_page.py`.

## Practical guidance

| r = p0 / P_target | action now |
|---|---|
| ≥ 3 | inspection and Fe-SMA patch, or equivalent strengthening |
| 1.5 to 3 | inspection and HFMI |
| 0.2 to 1.5 | inspection |
| 0.05 to 0.2 | re-inspection only |
| < 0.05 | none |

Re-inspect everything treated now, early in the extension. The ladder delivers 0.3 to 1.8 times the target, so halve the target, or divide it by about five if the inspection only finds cracks of 2 to 3 mm.

## Repository

```
ideaA_lte/      tower, shell, risk, QUBO, exact fronts, studies, farm
mooce/          annealers, scalarizations, Pareto tools
paper/scripts/  numbers and figures of the paper
paper/data/     computed numbers and figure data
results/ideaA/  saved fronts, benchmark and farm runs, study outputs
web/            interactive tool
tests/          quick checks
```

## Citation

```bibtex
@article{praphaphankul2026tower,
  title   = {Inspect widely, strengthen little, come back: cost–risk optimization of inspection and retrofit for aging wind turbine towers and farms},
  author  = {Praphaphankul, Nitipong and Khosakitchalert, Chavanont},
  journal = {Structures},
  note    = {submitted},
  year    = {2026}
}
```

## Author

Nitipong Praphaphankul, Department of Architecture, Chulalongkorn University · <https://nitipong.com>

## License

MIT, see [LICENSE](LICENSE).
