# the full rebuild, in order; every step writes its time and stops everything if it fails
cd /home/user/citizens/studio/generator; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1; T=/home/user/work/godot/rebuild; L=/home/user/work/godot/rebuild.log
step() { local s=$(date +%s.%N); bash -o pipefail -c "$2" > $T/$1.txt 2>&1; local c=$?; printf '%s %-9s exit %d  %5.1f s\n' $(date +%H:%M:%S) $1 $c $(echo "$(date +%s.%N) - $s" | bc) >> $L; if [ $c != 0 ] || grep -q "Traceback" $T/$1.txt; then echo "FAILED at $1" >> $L; tail -8 $T/$1.txt >> $L; exit 1; fi; }
echo "$(date +%H:%M:%S) start at $(git rev-parse --short HEAD)" > $L
# a change of the bodies themselves comes before all this: build_core.py core, eyes.py, women.py, builds.py, ways.py, paint_skin.py, photo_body.py; of the clothes: wardrobe.py NAME, unlined.py NAME, leaves.py NAME, tie.py, fitted.py, vee.py, build_levels.py NAME (docs/HOW_TO_ADD.md)
step comb "python3 comb.py && python3 sleek.py && python3 pony.py && python3 groom.py"
step trims "python3 trims.py"
step cloth "ls ../../people/outfits/*.people | xargs -n1 basename -s .people | xargs -P4 -n1 python3 build_levels.py && python3 tie.py"
# what tops and dresses hide of the skin: only after a change of a body or a top (about half an hour of one processor)
[ -n "$COVERS" ] && step covers "ls ../../people/outfits/*.people | xargs -n1 basename -s .people | xargs -P4 -n1 python3 covers.py"
step faces "python3 build_faces.py"
step body "python3 build_levels.py body"
step far "python3 build_hair_far.py"
step crowd "python3 build_crowd.py"
step people "seq 0 15 | xargs -P3 -n1 python3 build_people.py"
step book "python3 build_book.py"
step imports "python3 build_imports.py"
step levels "python3 ../tools/check_levels.py"
step check "python3 /home/user/kit/kit-pessoas/check_delivery.py /home/user/citizens/people"
tail -1 $T/check.txt >> $L; echo "$(date +%H:%M:%S) done" >> $L
