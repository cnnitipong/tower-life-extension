#!/bin/zsh
# v4 farm pipeline: per-class MILP fronts (4 option subsets) -> gap fill -> decomposition reference
# -> W / PBI-QUBO, NSGA, NSGA10 on the farm QUBO.  2 workers (machine is shared).
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=../results/ideaA/farm; NW=${NW:-2}
until grep -q TABLES_DONE $D/tables.log 2>/dev/null; do sleep 30; done
for farm in ${=FARMS:-F30 F12}; do
  # restricted subsets first (fast), full option set last
  python farm.py jobs $farm | awk '{print NF, $0}' | sort -rn -s -k1,1 | cut -d" " -f2- > $D/jobs_$farm.txt
  cat $D/jobs_$farm.txt | xargs -P $NW -I{} zsh -c 'set -- ${=1}; t=""; for a in "${@:2}"; do t="${t}_$a"; done; f=../results/ideaA/${1//|/__}; f=${f//=/-}_milp_bi$t.npz; [ -f "$f" ] && exit 0; nice -n 5 python exact.py milp $1 bi ${@:2} eps=40 tl=900 > ../results/ideaA/farm/log_milp_${1#*=}$t.txt 2>&1; nice -n 5 python exact.py fill $1 ${@:2} > ../results/ideaA/farm/log_fill_${1#*=}$t.txt 2>&1' _ {}
  echo "$farm FRONTS_DONE"
  nice -n 5 python farm_opt.py ref $farm
  for m in W PBI NSGA NSGA10; do
    for s0 in 0 5 10 15; do echo "$farm $m $s0 $((s0+5))"; done
  done | xargs -P $NW -L 1 zsh -c 'nice -n 5 python farm_opt.py run $0 $1 $2 $3 >> ../results/ideaA/farm/runs_$0.log 2>&1'
  echo "$farm RUNS_DONE"
done
