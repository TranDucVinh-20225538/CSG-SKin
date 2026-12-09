#!/bin/bash
#SBATCH --job-name=wo41-2p-trial
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo41/logs/dualproc_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo41/logs/dualproc_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo41
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
PY=.venv/bin/python
# 1-process 1-epoch timing
echo "=== 1proc start $(date) ==="
T0=$(date +%s)
$PY ${W}/code/train_wo41.py --item wo41trial --stage trial1p --backbone effb3 --config gw_lr30_d1 \
  --bottleneck 16 --recipe p8 --lambda_adv 2 --seed 42 --max_epochs 1 \
  --results_dir ${W}/runs_trial --ckpt_subdir trial1p --eval_mode d1 --skip_bestval \
  --num_workers 4 --tag_prefix trial1p_ --target_domain pad
T1=$(date +%s)
ONE=$((T1-T0))
echo "1proc_sec=$ONE"
# 2-process 1-epoch timing (two seeds in parallel on one GPU)
echo "=== 2proc start $(date) ==="
T2=$(date +%s)
$PY ${W}/code/train_wo41.py --item wo41trial --stage trial2p --backbone effb3 --config gw_lr30_d1 \
  --bottleneck 16 --recipe p8 --lambda_adv 2 --seed 42 --max_epochs 1 \
  --results_dir ${W}/runs_trial --ckpt_subdir trial2p_a --eval_mode d1 --skip_bestval \
  --num_workers 4 --tag_prefix trial2pa_ --target_domain pad &
PIDA=$!
$PY ${W}/code/train_wo41.py --item wo41trial --stage trial2p --backbone effb3 --config gw_lr30_d1 \
  --bottleneck 16 --recipe p8 --lambda_adv 2 --seed 52 --max_epochs 1 \
  --results_dir ${W}/runs_trial --ckpt_subdir trial2p_b --eval_mode d1 --skip_bestval \
  --num_workers 4 --tag_prefix trial2pb_ --target_domain pad &
PIDB=$!
wait $PIDA; RA=$?
wait $PIDB; RB=$?
T3=$(date +%s)
TWO=$((T3-T2))
echo "2proc_wall_sec=$TWO ra=$RA rb=$RB"
python3 - <<PY
one=$ONE; two=$TWO
ratio = two/one if one else 999
ok = ratio <= 1.6 and $RA==0 and $RB==0
open("$W/dualproc_decision.json","w").write(__import__("json").dumps({
  "one_proc_sec": one, "two_proc_wall_sec": two, "ratio_wall_over_one": ratio,
  "threshold": 1.6, "use_two_proc": ok, "ra": $RA, "rb": $RB}, indent=1))
print("ratio", ratio, "use_two_proc", ok)
PY
