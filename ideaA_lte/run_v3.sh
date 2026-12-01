#!/bin/zsh
# v3 (re-inspection time as a decision): exact MILP fronts, gap fill, then QUBO benchmark on A24t
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=../results/ideaA/v3; mkdir -p $D
NW=${NW:-4}
python v3.py jobs | while read -r line; do echo "$line"; done > $D/jobs.txt
# MILP fronts
cat $D/jobs.txt | xargs -P $NW -I{} zsh -c 'set -- ${=1}; f=../results/ideaA/$(echo "$1" )_milp_bi; t=""; for a in "${@:2}"; do case $a in noreinsp) t="_noreinsp";; r=*) t="_r${a#r=}";; esac; done; [ -f "$f$t.npz" ] && exit 0; nice -n 5 python exact.py milp $1 bi ${@:2} eps=40 tl=900 > ../results/ideaA/v3/log_milp_${1}${t}.txt 2>&1' _ {}
echo MILP_DONE
cat $D/jobs.txt | xargs -P $NW -I{} zsh -c 'set -- ${=1}; t=""; for a in "${@:2}"; do case $a in noreinsp) t="_noreinsp";; r=*) t="_r${a#r=}";; esac; done; nice -n 5 python exact.py fill $1 ${@:2} > ../results/ideaA/v3/log_fill_${1}${t}.txt 2>&1' _ {}
echo FILL_DONE
nice -n 5 python bench.py launch $NW A24t > $D/bench.log 2>&1
echo BENCH_DONE
