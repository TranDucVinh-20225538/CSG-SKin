#!/bin/bash
#SBATCH --job-name=wo41-partC2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --exclude=node002
#SBATCH --array=0-4%2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo41/logs/partC2_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo41/logs/partC2_%A_%a.err
# Each task packs two partC runs: (2*tid) and (2*tid+1)
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo41
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
T=${SLURM_ARRAY_TASK_ID}
A=$((2*T)); B=$((2*T+1))
echo "=== partC 2proc pack $A+$B host=$(hostname) $(date) ==="
SLURM_ARRAY_TASK_ID=$A .venv/bin/python ${W}/code/partC_task.py &
PA=$!
SLURM_ARRAY_TASK_ID=$B .venv/bin/python ${W}/code/partC_task.py &
PB=$!
wait $PA; RA=$?
wait $PB; RB=$?
echo "ra=$RA rb=$RB $(date)"
exit $(( RA!=0 || RB!=0 ? 1 : 0 ))
