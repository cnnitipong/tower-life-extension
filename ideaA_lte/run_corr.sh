#!/bin/zsh
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../results/ideaA/review; L=$R/run_corr.log; mkdir -p $R
SC=("A24u|corr=2" "A24L|corr=2")
for s in $SC; do python -c "import sys; from problem import Instance; Instance(sys.argv[1])" "$s" >> $L 2>&1; echo "tables $s" >> $L; done
echo TABLES_DONE >> $L
{ for s in $SC; do echo "$s x"; echo "$s noreinsp"; done; } |
xargs -P 4 -L 1 sh -c 'f=$(echo "$0_$1" | tr "|=," "___"); t=$(echo $1 | tr "," " " | sed "s/x//"); python exact.py milp "$0" bi $t eps=40 > "'$R'/log_$f.log" 2>&1 && python exact.py fill "$0" $t >> "'$R'/log_$f.log" 2>&1; echo "done $0 $1" >> "'$L'"'
echo CORR_DONE >> $L
