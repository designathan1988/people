# after.sh name : the steps a newly hung garment still needs, on audit/made
cd /home/user/citizens/studio/generator; export PYTHONDONTWRITEBYTECODE=1; for n in "$@"; do python3 -c "
import unlined, leaves; f='/home/user/audit/made/$n.people'; unlined.unlined(f); leaves.leaves(f)"; done
