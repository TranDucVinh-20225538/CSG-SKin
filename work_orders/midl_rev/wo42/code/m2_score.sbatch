#!/bin/bash
#SBATCH --job-name=wo42-m2score
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --exclude=node002
#SBATCH --qos=vip2
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo42/logs/m2score_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo42/logs/m2score_%j.err
set -euo pipefail
ROOT=/data2/cmdir/home/toandq/CSG-Skin-paperB
W=/data2/cmdir/home/toandq/midl_rev/wo42
REPO=$ROOT
cd "$ROOT"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/data2/cmdir/home/toandq/.conda/envs/torch-env/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts:${W}/code
echo "=== m2 score start $(date) host=$(hostname) ==="
# require all 30 feat packs
n=$(ls ${W}/feat1536/*.npz 2>/dev/null | wc -l)
echo "feat1536 packs=$n"
if [[ "$n" -lt 30 ]]; then
  echo "ERROR: expected 30 feat1536 npz, got $n" >&2
  ls ${W}/feat1536/ || true
  exit 2
fi
.venv/bin/python ${W}/code/run_m2_score.py
# patch REPORT Mục 2 section + copy + STATUS (commit left to login agent or finalize)
.venv/bin/python ${W}/code/patch_report_m2.py
echo "=== m2 score done $(date) ==="
