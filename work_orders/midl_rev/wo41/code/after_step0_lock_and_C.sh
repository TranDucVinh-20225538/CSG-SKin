#!/bin/bash
#SBATCH --job-name=wo41-lockC
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo41/logs/lockC_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo41/logs/lockC_%j.err
set -euo pipefail
W=/data2/cmdir/home/toandq/midl_rev/wo41
REPO=/data2/cmdir/home/toandq/CSG-Skin-paperB
echo "=== after step0 $(date) ==="
python3 - <<'PY'
import json
from pathlib import Path
W=Path('/data2/cmdir/home/toandq/midl_rev/wo41')
flag=W/'step0/STEP0_LOSS.flag'
rep=W/'step0/loss_compare.json'
assert flag.exists() and 'ok=True' in flag.read_text(), flag.read_text() if flag.exists() else 'missing'
d=json.load(open(rep))
bad=[c for c in d['checks'] if c.get('status')!='match']
assert not bad, bad
print('step0 OK', d['checks'])
PY
cp -a "$W/PRECOMMIT.draft.md" "$W/PRECOMMIT.md"
sha256sum "$W/PRECOMMIT.md" | tee "$W/PRECOMMIT.sha256"
SHA=$(cut -d' ' -f1 "$W/PRECOMMIT.sha256")
L="$(TZ=Asia/Saigon date '+%F %H:%M') ICT | WO-41 | PRECOMMIT locked sha256 $SHA (C→A→B→D; epoch ckpts); step0 matched | ~/midl_rev/wo41/PRECOMMIT.md"
echo "$L" | tee -a ~/midl_rev/STATUS.md >> "$REPO/work_orders/midl_rev/STATUS.md"
TRIAL=$(sbatch --parsable "$W/code/dualproc_trial.sbatch")
echo "$TRIAL" > "$W/dualproc_jobid.txt"
CHOOSE=$(sbatch --parsable --dependency=afterany:$TRIAL "$W/code/submit_partC_after_trial.sh")
echo "trial=$TRIAL chooseC=$CHOOSE"
echo "$CHOOSE" > "$W/chooseC_jobid.txt"
L2="$(TZ=Asia/Saigon date '+%F %H:%M') ICT | WO-41 | dualproc trial $TRIAL; choose/submit partC job $CHOOSE | dualproc_trial.sbatch"
echo "$L2" | tee -a ~/midl_rev/STATUS.md >> "$REPO/work_orders/midl_rev/STATUS.md"
