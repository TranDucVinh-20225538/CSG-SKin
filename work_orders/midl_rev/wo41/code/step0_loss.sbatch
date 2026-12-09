#!/bin/bash
#SBATCH --job-name=wo41-step0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo41/logs/step0_loss_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo41/logs/step0_loss_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo41
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
echo "=== WO-41 step0 loss compare $(date) host=$(hostname) ==="
.venv/bin/python ${W}/code/step0_loss_compare.py
echo "=== done $(date) ==="
