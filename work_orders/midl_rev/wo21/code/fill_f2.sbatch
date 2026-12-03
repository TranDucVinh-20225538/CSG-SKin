#!/bin/bash
#SBATCH --job-name=wo21-fillF2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --qos=vip2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo21/logs/fillF2_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo21/logs/fillF2_%A_%a.err
# WO-21 fill stage F2: two selected lambdas (LAM_A, LAM_B from fill_selection.json) x seeds {52,62,72,82}; task = lam_idx*4 + seed_idx
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB; W=/data2/cmdir/home/toandq/midl_rev/wo21
cd "$ROOT"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
T=${SLURM_ARRAY_TASK_ID}
LAM=$([ $((T/4)) -eq 0 ] && echo "$LAM_A" || echo "$LAM_B"); SEED=$(python3 -c "print([52,62,72,82][${T}%4])")
echo "=== WO-21 F2 lam=${LAM} seed=${SEED} node=$(hostname) $(date) ==="
.venv/bin/python ${W}/code/wo21_fill_train.py --lam ${LAM} --seed ${SEED} --num_workers 4
echo "=== done $(date) ==="
