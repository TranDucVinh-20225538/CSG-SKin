#!/bin/bash
#SBATCH --job-name=wo17-reeval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo17/logs/reeval_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo17/logs/reeval_%j.err
# WO-17: re-evaluate the two finished screen checkpoints (s01 K16, s02 K64) on a node other than node002 (s01 features had |z| up to 1e10 there).
set -euo pipefail
ROOT="/data2/cmdir/home/toandq/CSG-Skin-paperB"
export PYTHONUNBUFFERED=1 PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:/data2/cmdir/home/toandq/midl_rev/wo17/code
cd "${ROOT}"
echo "node $(hostname) $(date)"
"${ROOT}/.venv/bin/python" /data2/cmdir/home/toandq/midl_rev/wo17/code/eval_only.py single_effb3_k16_T3_strong_ladv2_s42 single_effb3_k64_T3_strong_ladv2_s42
