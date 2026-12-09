#!/bin/bash
#SBATCH --job-name=wo44-E
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip2
#SBATCH --array=0-29%2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo44/logs/E_%A_%a.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo44/logs/E_%A_%a.err
# Order (WO44): five λ0.5 → five 0.1 → five 1 → single 0.5 → 0.1 → 1; each × 5 seeds.
# task = block*5 + seed_idx; blocks 0..5 as above.
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo44
W41=/data2/cmdir/home/toandq/midl_rev/wo41
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W41}/code
T=${SLURM_ARRAY_TASK_ID}
BLOCK=$((T / 5))
SI=$((T % 5))
SEEDS=(42 52 62 72 82)
SEED=${SEEDS[$SI]}
case $BLOCK in
  0) CFG=five; LAM=0.5 ;;
  1) CFG=five; LAM=0.1 ;;
  2) CFG=five; LAM=1 ;;
  3) CFG=single; LAM=0.5 ;;
  4) CFG=single; LAM=0.1 ;;
  5) CFG=single; LAM=1 ;;
  *) echo bad block; exit 2 ;;
esac
echo "=== WO44 E task=$T cfg=$CFG lam=$LAM seed=$SEED host=$(hostname) $(date) ==="
if [[ "$CFG" == "five" ]]; then
  # lam_tag for float: use run_tag with decimal as in dry_run
  TAG="single_effb3_k16_T3_strong_cursched_ladv${LAM}_s${SEED}"
  .venv/bin/python ${W41}/code/train_wo41.py \
    --item wo44 --stage E5h --backbone effb3 --config T3_strong_cursched \
    --bottleneck 16 --recipe current --lambda_adv ${LAM} --seed ${SEED} \
    --eval_mode full --skip_bestval --skip_done --num_workers 6 --target_domain pad \
    --run_tag "${TAG}" --results_dir ${W}/runs --ckpt_subdir wo44
else
  # omit _recp8 in --run_tag; train_wo41 appends _recp8 via recipe p8
  TAG="wo41C_single_k16_s07_ladv${LAM}_s${SEED}"
  .venv/bin/python ${W41}/code/train_wo41.py \
    --item wo44 --stage E1h --backbone effb3 --config gw_lr30_d1 \
    --bottleneck 16 --recipe p8 --lambda_adv ${LAM} --seed ${SEED} \
    --eval_mode full --save_epoch_ckpts --skip_done --num_workers 6 --target_domain pad \
    --run_tag "${TAG}" --results_dir ${W}/runs --ckpt_subdir wo44
fi
echo "=== done $(date) ==="
