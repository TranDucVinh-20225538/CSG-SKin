#!/bin/bash
#SBATCH --job-name=wo17-screen
#SBATCH --array=4-9%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo17/logs/screen_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo17/logs/screen_%A_%a.err
# Re-submission of tasks 4-9 with 4 CPUs, not on node002 (corrupt activations there, see STATUS.md).
# WO-17 screen: 10 bottleneck single-encoder configs, lambda 2, seed 42, EffB3, eval_mode d1 (V1 + ID bal acc only).
set -euo pipefail
ROOT="/data2/cmdir/home/toandq/CSG-Skin-paperB"; W="/data2/cmdir/home/toandq/midl_rev/wo17"
export PYTHONUNBUFFERED=1
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
cd "${ROOT}"
read -r CFG K REC < <("${ROOT}/.venv/bin/python" ${W}/code/wo17_plan.py "${SLURM_ARRAY_TASK_ID}")
echo "=== WO-17 screen task=${SLURM_ARRAY_TASK_ID} cfg=${CFG} K=${K} recipe=${REC} node=$(hostname) start $(date) ==="
"${ROOT}/.venv/bin/python" -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
"${ROOT}/.venv/bin/python" ${W}/code/train_wo17.py --item wo17 --stage screen --backbone effb3 --config "${CFG}" \
  --bottleneck "${K}" --recipe "${REC}" --lambda_adv 2 --seed 42 --results_dir ${W}/runs --ckpt_subdir screen \
  --eval_mode d1 --skip_done --num_workers 4
echo "=== done $(date) ==="
