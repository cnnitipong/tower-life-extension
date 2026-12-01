#!/bin/zsh
# reviewer-requested scenarios: tables (sequential), then exact fronts + gap filling, 4 at a time
cd "$(dirname $0)"; source ../.venv/bin/activate
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../results/ideaA/review; L=$R/run.log; mkdir -p $R
SC=("A24u|scf_door_fix=1.88" "A24u|scf_door_fix=2.93" "W24u|scf_door=1.88" "A24L|scf_door=1.88"
    "A24u|door_ang=290" "A24u|sig_res_aw=355|sig_res_hfmi=355" "A24L|sig_res_aw=355|sig_res_hfmi=355"
    "A24u|a_H=0.5|r_H=0.85" "A24u|T1=2.5" "A24u|T1=3.75")
for s in $SC; do python -c "import sys; from problem import Instance; Instance(sys.argv[1])" "$s" >> $L 2>&1; echo "tables $s" >> $L; done
echo TABLES_DONE >> $L
{ for s in $SC; do echo "$s x"; echo "$s noreinsp"; done; echo "A24u nofes"; echo "A24u noreinsp,nofes"; } |
xargs -P 4 -L 1 sh -c 'f=$(echo "$0_$1" | tr "|=," "___"); t=$(echo $1 | tr "," " " | sed "s/x//"); python exact.py milp "$0" bi $t eps=40 > "'$R'/log_$f.log" 2>&1 && python exact.py fill "$0" $t >> "'$R'/log_$f.log" 2>&1; echo "done $0 $1" >> "'$L'"'
echo REVIEW_DONE >> $L
