#!/bin/bash
#SBATCH --job-name=wo41-partC
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --exclude=node002
#SBATCH --array=0-9%2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo41/logs/partC_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo41/logs/partC_%A_%a.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo41
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
echo "=== partC 1proc task=${SLURM_ARRAY_TASK_ID} host=$(hostname) $(date) ==="
.venv/bin/python ${W}/code/partC_task.py
echo "=== done $(date) ==="
