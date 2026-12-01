# Solver review analyses (Idea A, wind-tower life extension)

All numbers in `summary.json` (keys `task1_*` ... `task5_*`). Scripts: `ideaA_lte/review_stats.py`
(task 1), `review_runs.py` (new runs, tasks 2-3), `review_newruns.py` (indicators for tasks 2-3),
`review_penalty.py` (task 4), `review_farm_decomp.py` (task 5). No existing file was changed.
New run files: `runs/*.npz`; logs: `logs/`; cached references: `farm_ref_F12.npz`, `farm_ref_F30.npz`
(QUBO-space union front `Rq`, exact front `Fopt`), exact tower-P caches `farm_Pcache_*.pkl`.
Job lists actually executed: `jobs2.txt`, `jobs3.txt` (`jobs.txt` was aborted and restarted as `jobs2.txt`).

## Indicators (same definitions as the paper scripts)
* HV ratio, IGD+: as `analyze.py` / `farm_opt.analyze` (normalised by the reference extremes, ref point 1.1).
* Additive epsilon I_eps+ (new): normalised space, 0 = run covers the reference.
* Single tower: reference in QUBO space = `analyze.reference` (MILP + all 20x5 runs); cost gap in the exact
  space at P <= 0.5/1/2 % against the best-known exact front `FB` of `paper_numbers.single` (MILP fronts,
  rule/ladder plans and all benchmark plans). `HVeng` as `analyze.py`.
* Farm: `gapq_med` = `farm_opt.analyze` "gap_med" (median surrogate cost gap over union-front points, with
  coverage); `gapq@e` surrogate gap at R2_farm <= e; `gapx@e` exact gap at E[N] <= e against the exact front
  incl. baselines (= paper "eng_gap_at_EN"). Recomputed task-1 medians reproduce F12/F30_summary.json exactly.
* Tests vs W: two-sided Mann-Whitney rank-sum (primary), Wilcoxon signed-rank on seed pairs (meaningful
  for PBI, whose first anneal per weight is W's anneal with the same seed, and for W57/W88 vs W seeds 0-4),
  Holm over the methods compared within one instance and indicator. A12 = P(method better) + 0.5 P(tie)
  (direction already accounts for higher/lower-is-better). With 5 vs 20 seeds the smallest attainable
  rank-sum p is ~4e-5 before Holm.

## Task 1 (existing runs)
Single tower bi-objective only (tri-objective not analysed). 20 seeds per method. W and PBI are almost
deterministic (IQR of HV ~1e-4), so tiny differences are "significant"; read the effect sizes in the
units of the indicator. The 1 % cost gap is a single point of a staircase and jumps between plans (e.g.
B24u: W/PBI/HYB all 6.1 %, NSGA 4.8 %), so 0.5 % and 2 % are also given.

## Task 2 (fairer NSGA-II, F30 and F12)
Existing NSGA (`bench.nsga`): integer plan encoding (one gene per tower x detail, 12 options), access and
mobilisation variables derived, so every individual is feasible; mutation = per-gene uniform reset, rate
1.5 / n_genes; UX crossover; pop 100; `eliminate_duplicates`; result = final non-dominated population.
The mutation already respects the encoding; it was kept unchanged (b). Added: (a) unbounded external archive
of every evaluated plan (non-dominated filter), reported alongside the final population; (c) seeded variant:
327 class-level rule candidates (14 rule families of `studies.rule_plans` with the same k on every tower,
40 risk-ladder plans with one tower target, doors+flanges inspect / +re-insp / Fe-SMA variants), all charged
to the budget, up to 50 chosen by non-dominated sorting for the initial population, rest random.
Budgets: NSGA 682 200 / NSGA10 6 822 100 evaluations (F30), 306 500 / 3 064 800 (F12), from
`farm/<farm>_budget.json`. 5 seeds per variant (F30 and F12, both budgets).
Caveats: pymoo 0.6.2 does not seed the global RNG used by the mutation, so the saved NSGA runs are not
reproducible; the "arch" variant is an independent replicate of the same algorithm, not a replay. Evaluation
was vectorised (numba) for speed; checked equal to `Farm.F_fast` to 1e-10. Wall times are not comparable
with the paper's (different machine load); budgets are in evaluations.
The rule candidates alone (no search) score F30 HV 0.9961, gapx@0.3 7.47 %; the seeded archive equals this
at both budgets, i.e. the GA adds almost nothing beyond its seeds, and the seeded final population is much
worse than its archive (crowding drifts it to the extremes). HV ratio barely separates W (0.9960) from the
rule candidates (0.9961): it is dominated by the front extremes and is a weak discriminator here.

## Task 3 (W at PBI wall time, F30)
Paper times: PBI/W = 1335/373 s = 3.58. W with 57 reads (16 x 3.58) and with 88 reads, 5 seeds each.
Under the (heavily loaded, varying) machine during this study: W16 rerun 825 s, PBI rerun 1427-1576 s
(median 1501), W57 1946 s, W88 2055 s (medians). Both W variants therefore used at least PBI's wall time;
time does not scale linearly with reads (fixed per-weight overhead). The W16 and PBI reruns reproduce the
saved seed-0 fronts exactly. More reads give W fronts that strictly dominate 23 of the 322 decomposition
reference points (max 1.2 % cost), i.e. the reference is near- but not fully exact.

## Task 4 (penalty-only QUBO, A24u, no repair)
10 weights (das_dennis(2,9)), 5 seeds x 64 reads x 600 sweeps, raw samples (only the annealer's own greedy
descent on the same energy). Current access-penalty weight P = 2 (normalised objectives). "native": one-hot
by the annealer's moves (as in all paper runs); "penalty": plain bit-flip SA, one-hot also as square
penalty with the same P. Extra sweep down to 0.002x to find where violations start.

## Task 5 (farm decomposition, exact)
Class candidate plans = all plans of the four gap-filled class MILP fronts + do-nothing, exact tower P under
the farm posterior; E[N] is additive, so the farm optimum is a multiple-choice knapsack per crew set (6
closed sets incl. "mid-term only"). Reproduces / slightly improves the paper's opt_cost_at (F30 E[N]=0.3:
657.1 vs 669.4 kEUR; the paper front was found in R2 space). "Towers planned independently" is ambiguous:
C1 = uniform per-tower target and every tower pays its own crews; the paper's 'tower-by-tower (own
mobilisation)' baseline makes the same choices but costs them with SHARED mobilisation (= C2 here), which
is why its saving (~10 %) is much smaller than C1-C4. Placement study: F30 all 20 random layouts evaluable
(all 10 wake-bin x toughness classes exist); F12 only 6 of 20 (others need classes without raw tables:
skipped). Posterior w(U) recomputed per layout from the raw tables; class fronts NOT re-solved (seed-3
fronts re-evaluated exactly) - an approximation.
