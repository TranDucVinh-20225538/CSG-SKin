#!/bin/bash
#SBATCH --job-name=wo07-chk
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --exclude=node002
#SBATCH --output=/data2/cmdir/home/toandq/midl_rev/wo07/logs/chk_%j.out
#SBATCH --error=/data2/cmdir/home/toandq/midl_rev/wo07/logs/chk_%j.err
set -euo pipefail
ROOT="/data2/cmdir/home/toandq/CSG-Skin-paperB"
export PYTHONUNBUFFERED=1
export PYTHONPATH=/data2/hpcshared/Vinh/CSG-Skin:${ROOT}/scripts
cd "${ROOT}"
"${ROOT}/.venv/bin/python" /data2/cmdir/home/toandq/midl_rev/wo07/code/selfcheck.py
