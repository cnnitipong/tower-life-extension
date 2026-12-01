#!/bin/zsh
# gap-filling pass on all sensitivity fronts and the main v2 fronts, 4 at a time
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=../results/ideaA/sens/fill.log
{ for n in A24u A24L W24u B24u A24n A8u; do echo "$n"; done
  for n in A24u A24L W24u; do echo "$n noreinsp"; done
  python sens.py jobs; } | grep -v "^A24u|p_db=0.15$" \
 | xargs -P 4 -L 1 sh -c 'python exact.py fill "$0" $1 >> ../results/ideaA/sens/fill.log 2>&1'
echo FILL_DONE >> $L
