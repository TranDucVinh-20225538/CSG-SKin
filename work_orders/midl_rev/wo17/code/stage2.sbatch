#!/bin/bash
#SBATCH --job-name=wo17-stage2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo17/logs/stage2_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo17/logs/stage2_%A_%a.err
# WO-17 stage 2: passing config(s) from stage2_plan.json x lambda {0,2} x seeds {42,52,62,72,82}; array task = cfg*10 + lam_idx*5 + seed_idx.
# Submitted by screen_gate.py as: sbatch --array=0-(10*n_cfg-1)%2 stage2.sbatch   (estimate: 0.75 GPU-h at 8 CPU; 2 CPU is slower, same GPU-h order; cap 12 GPU-h by plan)
set -euo pipefail
ROOT="/data2/cmdir/home/toandq/CSG-Skin-paperB"; W="/data2/cmdir/home/toandq/midl_rev/wo17"
export PYTHONUNBUFFERED=1
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
cd "${ROOT}"
T=${SLURM_ARRAY_TASK_ID}
read -r CFG K REC LAM SEED < <("${ROOT}/.venv/bin/python" -c "
import json; p=json.load(open('${W}/stage2_plan.json'))['configs'][${T}//10]
lam=[0,2][(${T}%10)//5]; seed=[42,52,62,72,82][${T}%5]
print(p['config'],p['K'],p['recipe'],lam,seed)")
echo "=== WO-17 stage2 task=${T} cfg=${CFG} K=${K} recipe=${REC} lam=${LAM} seed=${SEED} node=$(hostname) start $(date) ==="
"${ROOT}/.venv/bin/python" ${W}/code/train_wo17.py --item wo17 --stage stage2 --backbone effb3 --config "${CFG}" \
  --bottleneck "${K}" --recipe "${REC}" --lambda_adv "${LAM}" --seed "${SEED}" --results_dir ${W}/runs --ckpt_subdir stage2 \
  --eval_mode full --skip_bestval --skip_done --num_workers 2
echo "=== done $(date) ==="
