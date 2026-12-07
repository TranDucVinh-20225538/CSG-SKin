#!/bin/bash
#SBATCH --job-name=wo40-bestval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo40/logs/bestval_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo40/logs/bestval_%A_%a.err
# WO-40 mục 1: array 0-9 = 10 stage2 tags; %2 => at most 2 GPU. Est 0.1-0.3 GPU-h each (~2 GPU-h total).
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo40
cd "$ROOT"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code:/data2/cmdir/home/toandq/midl_rev/wo17/code
echo "=== WO-40 bestval task=${SLURM_ARRAY_TASK_ID} host=$(hostname) start $(date) ==="
.venv/bin/python ${W}/code/eval_bestval.py
echo "=== done $(date) ==="
