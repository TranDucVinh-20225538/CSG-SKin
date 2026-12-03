#!/bin/bash
# WO-21 fill watcher: submits F1 (+ selector chained afterany) only when NO wo17-* / wo07-chk job is queued or running (so no slot is taken from them).
# Never cancels anything. Polls every 5 min; needs 2 consecutive clean polls.
W=/data2/cmdir/home/toandq/midl_rev/wo21; clean=0
while true; do
  n=$(squeue -u "$USER" -h -o "%j" | grep -c -E '^(wo17-|wo07-chk)')
  if [ "$n" -eq 0 ]; then clean=$((clean+1)); else clean=0; fi
  echo "$(TZ=Asia/Saigon date '+%F %T ICT') blocking_jobs=$n clean_polls=$clean" >> $W/logs/fill_watch.log
  if [ "$clean" -ge 2 ]; then
    CMD1="sbatch --parsable --array=0-2%2 --exclude=node002 $W/code/fill_f1.sbatch"
    echo "$(TZ=Asia/Saigon date '+%F %T ICT') SBATCH: $CMD1" >> $W/logs/fill_watch.log
    J1=$($CMD1); echo "F1 job $J1" >> $W/logs/fill_watch.log
    CMD2="sbatch --parsable --dependency=afterany:$J1 --exclude=node002 $W/code/fill_selector.sbatch"
    echo "SBATCH: $CMD2" >> $W/logs/fill_watch.log
    J2=$($CMD2); echo "selector job $J2" >> $W/logs/fill_watch.log
    echo "$J1 $J2" > $W/fill_jobids.txt; exit 0
  fi
  sleep 300
done
