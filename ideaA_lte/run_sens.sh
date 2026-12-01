#!/bin/zsh
# cost/POD sensitivity: tables (sequential), then MILP fronts 4 at a time
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=../results/ideaA/sens/run.log; mkdir -p ../results/ideaA/sens
python sens.py tables >> $L 2>&1
echo TABLES_DONE >> $L
python sens.py jobs | while read name tag; do
  out="../results/ideaA/$(echo $name | sed 's/|/__/g; s/=/-/g')_milp_bi${tag:+_$tag}.npz"
  [ -f "$out" ] || echo "$name${tag:+ $tag}"
done | xargs -P 4 -L 1 sh -c 'python exact.py milp "$0" bi $1 eps=40 > "../results/ideaA/sens/log_$(echo $0 | tr "|=" "__")_$1.log" 2>&1; echo "done $0 $1" >> ../results/ideaA/sens/run.log'
echo SENS_DONE >> $L
