#!/bin/zsh
# remaining v2 MILP fronts, 4 in parallel (A24u/A24L bi already running separately)
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=../results/ideaA/v2_pipeline.log
python exact.py milp W24u bi >> $L 2>&1 &
python exact.py milp B24u bi >> $L 2>&1 &
wait
python exact.py milp A24u bi noreinsp >> $L 2>&1 &
python exact.py milp A24L bi noreinsp >> $L 2>&1 &
python exact.py milp W24u bi noreinsp >> $L 2>&1 &
wait
while pgrep -f "exact.py milp A24[uL] bi$" >/dev/null; do sleep 30; done
echo MILP_DONE >> $L
