# all.sh names... : from the state before, everything anew, into the project
O=/home/user/citizens/people/outfits; cd /home/user/citizens/studio/generator; export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
one() { n=$1; t=/home/user/audit/work_clothes/new; f=/home/user/audit/made/$n; if [ ! -e $f.people ]; then f=/home/user/audit/keep_clothes/$n; cp /home/user/audit/bako/$n.people $2/; else cp $f.people $2/; fi; cp ${f}_fold.png ${f}_info.png $2/; python3 - $n <<'P' && python3 vee.py $n && python3 covers.py $n
import sys,fitted
if sys.argv[1] in fitted.KIND: fitted.take_in(sys.argv[1])
if sys.argv[1] in fitted.LEGS: fitted.falls(sys.argv[1])
P
}
export -f one; printf '%s\n' "$@" | xargs -P${N:-2} -I{} bash -c "one {} $O"
