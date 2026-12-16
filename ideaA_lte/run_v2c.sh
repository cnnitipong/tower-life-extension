#!/bin/zsh
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
G=../results/ideaA/logs2
python analyze.py v2 > $G/analyze_v2.log 2>&1 &
( python exact.py milp A24n bi; python studies.py fidelity A24u W24u B24u A24L; for n in A24u A24L W24u; do echo "== reinsp $n"; python studies.py reinsp $n; done
  for n in A24u A24L; do echo "== uls $n"; python studies.py uls $n; done
  for n in A24u W24u B24u A24L; do echo "== rules $n"; python studies.py rules $n; done ) > $G/studies_a.log 2>&1 &
( for n in A24u W24u; do echo "== r1r2 $n"; python studies.py r1r2 $n; done ) > $G/studies_r1r2.log 2>&1 &
( for n in A24u A24L W24u B24u; do echo "== mc $n"; python studies.py mc $n; done ) > $G/studies_mc.log 2>&1 &
wait
echo ALL_DONE >> $G/studies_a.log
