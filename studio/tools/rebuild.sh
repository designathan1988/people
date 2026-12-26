# the full rebuild, in order; every step writes its time and stops everything if it fails
cd /home/user/citizens/studio/generator; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1; T=/home/user/work/godot/rebuild; L=/home/user/work/godot/rebuild.log
step() { local s=$(date +%s.%N); bash -o pipefail -c "$2" > $T/$1.txt 2>&1; local c=$?; printf '%s %-9s exit %d  %5.1f s\n' $(date +%H:%M:%S) $1 $c $(echo "$(date +%s.%N) - $s" | bc) >> $L; if [ $c != 0 ] || grep -q "Traceback" $T/$1.txt; then echo "FAILED at $1" >> $L; tail -8 $T/$1.txt >> $L; exit 1; fi; }
echo "$(date +%H:%M:%S) start at $(git rev-parse --short HEAD)" > $L
step comb "python3 comb.py && python3 sleek.py && python3 pony.py && python3 build_hair_far.py"
step crowd "python3 build_crowd.py"
step people "seq 0 15 | xargs -P3 -n1 python3 build_people.py"
step book "python3 build_book.py"
step imports "python3 build_imports.py"
step levels "python3 ../tools/check_levels.py"
step check "python3 /home/user/kit/kit-pessoas/check_delivery.py /home/user/citizens/people"
tail -1 $T/check.txt >> $L; echo "$(date +%H:%M:%S) done" >> $L
