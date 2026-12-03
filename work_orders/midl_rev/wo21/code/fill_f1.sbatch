#!/bin/bash
#SBATCH --job-name=wo21-fillF1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --qos=vip2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo21/logs/fillF1_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo21/logs/fillF1_%A_%a.err
# WO-21 fill stage F1 (PRECOMMIT_AMEND1.md): prior0, seed 42, lambda {0.05,0.1,0.2}. Submit: sbatch --array=0-2%2 --exclude=node002
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB; W=/data2/cmdir/home/toandq/midl_rev/wo21
cd "$ROOT"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
LAM=$(python3 -c "print([0.05,0.1,0.2][${SLURM_ARRAY_TASK_ID}])")
echo "=== WO-21 F1 lam=${LAM} seed=42 node=$(hostname) $(date) ==="
.venv/bin/python ${W}/code/wo21_fill_train.py --lam ${LAM} --seed 42 --num_workers 4
echo "=== done $(date) ==="
