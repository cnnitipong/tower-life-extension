#!/bin/zsh
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nice -n 5 python farm.py tables F30
nice -n 5 python farm.py tables F12
echo TABLES_DONE
