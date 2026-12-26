cd /home/user/audit/work_clothes/h; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1; for n in "$@"; do python3 make.py $n && bash after.sh $n; done
