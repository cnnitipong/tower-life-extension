# tower-life-extension

Code, inputs and results for risk-based inspection and retrofit planning of aging wind turbine towers and farms.

![overview](figures/01_overview.png)

## Workflow

![workflow](figures/03_workflow.png)

1. Tower and loads: OpenSees beam model of the NREL 5-MW tower, spectral fatigue for three sites (`ideaA_lte/tower.py`).
2. Detail failure probability: crack growth, detection, storm fracture and updating on survival, for every weld and option (`ideaA_lte/rbi.py`, `ideaA_lte/rbi2.py`).
3. Planning problem: costs, exact system risk and its quadratic form as a QUBO (`ideaA_lte/problem.py`).
4. Solvers: W-QUBO and PBI-QUBO annealing, exact MILP fronts, NSGA-II (`mooce/`, `ideaA_lte/exact.py`, `ideaA_lte/bench.py`).
5. Wind farm: wake damage factors, tower classes, mobilization, farm QUBO (`ideaA_lte/farm.py`, `ideaA_lte/farm_opt.py`).
6. Checks: OpenFAST loads (`aero/`), joint input uncertainty, corrosion, full-tower shell, buckling and weld models, crew-hour limit (`ideaA_lte/review_*.py`, `ideaA_lte/fea2_*.py`, `ideaA_lte/farm_capacity.py`).

## Figures

Tower details and decisions

![details](figures/02_tower_details_and_decisions.png)

Tower model and fatigue demand

![tower model](figures/04_tower_model.png)

Risk without action and with the 1 % plan, case A

![risk](figures/07_risk_and_plan_case_A.png)

Cost-risk fronts

![fronts](figures/08_cost_risk_fronts.png)

Wind farm

![farm](figures/10_wind_farm.png)

![farm plan](figures/11_farm_plan.png)

Aeroelastic loads and joint uncertainty

![aero](figures/12_aeroelastic_and_joint_uncertainty.png)

Full-tower shell model and buckling

![shell](figures/13_full_tower_shell_and_buckling.png)

## Contents

```
ideaA_lte/      models, risk, planning problem, studies, farm, checks
mooce/          annealers, scalarizations, Pareto tools
aero/           OpenFAST runs and post-processing
paper/scripts/  result numbers
paper/data/     computed numbers
results/ideaA/  saved fronts, benchmark, farm and check runs
tests/          quick checks
figures/        figures
```

## Install

```bash
pip install -r requirements.txt
```

## Example

```python
import sys; sys.path[:0] = ["ideaA_lte", "."]
from problem import Instance
from guide import ladder

I = Instance("A24u")
plan = ladder(I.s1[:, 0] / 0.005, (3, 1.5, 0.2, 0.05))
cost, p_sys = I.F(plan[None], "bi", "exact")[0]
print(f"{cost:.1f} kEUR, P_sys = {100 * p_sys:.2f} %")
```

Probability tables are built on first use and cached in `results/ideaA/`.

## Reproduce

```bash
bash ideaA_lte/run_v3.sh
bash ideaA_lte/run_farm.sh
bash ideaA_lte/run_review.sh
python paper/scripts/paper_numbers.py
```

## License

MIT
