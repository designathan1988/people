# god.sh : single pictures out of the test project, waiting for its turn
exec flock /home/user/work/godot.lock env SYNC=1 T=900 bash /home/user/audit/work_godot/inner5.sh dir=/home/user/audit/one size=1400x1700 calm=60 "$@"
