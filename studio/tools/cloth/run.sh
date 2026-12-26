# run.sh jobs view out sims... : with the new garments
cd /home/user/audit/work_clothes/h; export NEW=/home/user/audit/work_clothes/new; j=$1; v=$2; o=$3; shift 3; node sim.mjs $j > /dev/null; python3 two.py $o $v "$@"
