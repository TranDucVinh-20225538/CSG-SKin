#!/bin/bash
#SBATCH --job-name=wo41-subC
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo41/logs/subC_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo41/logs/subC_%j.err
set -euo pipefail
W=/data2/cmdir/home/toandq/midl_rev/wo41
REPO=/data2/cmdir/home/toandq/CSG-Skin-paperB
USE2=0
if [[ -f $W/dualproc_decision.json ]]; then
  USE2=$(python3 -c "import json; print(1 if json.load(open('$W/dualproc_decision.json')).get('use_two_proc') else 0)")
fi
if [[ "$USE2" == "1" ]]; then
  PC=$(sbatch --parsable "$W/code/partC_2proc.sbatch")
  MODE=2proc
else
  PC=$(sbatch --parsable "$W/code/partC.sbatch")
  MODE=1proc
fi
echo "$PC" > "$W/partC_jobid.txt"
echo "submitted partC $PC mode=$MODE"
L="$(TZ=Asia/Saigon date '+%F %H:%M') ICT | WO-41 | part C submitted job $PC ($MODE); priority first after PRECOMMIT lock | partC*.sbatch"
echo "$L" | tee -a ~/midl_rev/STATUS.md >> "$REPO/work_orders/midl_rev/STATUS.md"
