#!/bin/bash
#SBATCH --job-name=wo42-m2fwd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip2
#SBATCH --array=0-29%1
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo42/logs/m2fwd_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo42/logs/m2fwd_%A_%a.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo42
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:/data2/cmdir/home/toandq/midl_rev/wo17/code:${W}/code
echo "=== m2 forward task=${SLURM_ARRAY_TASK_ID} host=$(hostname) $(date) ==="
.venv/bin/python ${W}/code/run_m2_forward.py
echo "=== done $(date) ==="
