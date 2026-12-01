#!/bin/zsh
# v2 pipeline: tables -> MILP fronts (two at a time)
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=../results/ideaA/v2_pipeline.log
python problem.py A8u A24u W24u B24u A24L A24n >> $L 2>&1
echo TABLES_DONE >> $L
python exact.py milp A8u bi >> $L 2>&1 &
python exact.py milp A24n bi >> $L 2>&1 ; wait
python exact.py milp A24u bi >> $L 2>&1 &
python exact.py milp A24L bi >> $L 2>&1 ; wait
python exact.py milp W24u bi >> $L 2>&1 &
python exact.py milp B24u bi >> $L 2>&1 ; wait
python exact.py milp A24u bi noreinsp >> $L 2>&1 &
python exact.py milp A24L bi noreinsp >> $L 2>&1 ; wait
python exact.py milp W24u bi noreinsp >> $L 2>&1
echo MILP_DONE >> $L
