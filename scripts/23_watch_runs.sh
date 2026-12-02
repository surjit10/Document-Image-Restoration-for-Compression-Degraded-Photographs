#!/bin/bash
# Health check of the SmartDoc exploratory runs every 20 minutes. Prints one status block per check; lines starting with ALERT need attention.
cd /home2/shouryasarkar/dip-document-restoration
declare -A LAST
dirs=(explore_A2_psm3 explore_D explore_D_psm3)
tick=0
while true; do
  tick=$((tick+1)); now=$(date +%H:%M)
  running=$(squeue -h -u $USER -o "%j" | grep -c "^sd_")
  echo "[$now] check $tick: $running sd_ job(s) in queue/running"
  squeue -h -u $USER -o "   %i %j %T %M %C" | grep " sd_"
  # failed / killed jobs since the runs started today
  sacct -u $USER -S today -X -n -P -o JobID,JobName,State,ExitCode,Elapsed | grep -E "\|sd_" | grep -E "FAILED|OUT_OF_MEMORY|TIMEOUT|NODE_FAIL" | sed 's/^/ALERT job problem: /'
  for d in "${dirs[@]}"; do
    p=outputs/smartdoc_qa/v2v3/$d
    [ -d $p/records ] || continue
    n=$(find $p/records -name '*.json' | wc -l)
    prev=${LAST[$d]:-$n}; delta=$((n-prev)); LAST[$d]=$n
    lastlog=$(grep -h "items/min" $p/run_*.log 2>/dev/null | tail -1 | sed 's/^[0-9-]* //' | cut -c1-90)
    errs=$(grep -h -c " ERROR" $p/run_*.log 2>/dev/null | paste -sd+ | bc 2>/dev/null)
    echo "   $d: $n records (+$delta in 20 min); item errors in log: ${errs:-0}; last: $lastlog"
    [ "$tick" -gt 1 ] && [ "$delta" -eq 0 ] && [ "$running" -gt 0 ] && echo "ALERT $d: no new records in 20 min (stalled or finished?)"
    [ "${errs:-0}" -gt 0 ] && echo "ALERT $d: ${errs} item-level ERROR line(s) in the run log"
  done
  for f in ~/slurm_logs/sd_x_*.out ~/slurm_logs/sd_v2*.out; do
    [ -f "$f" ] && grep -l "Traceback\|MemoryError\|Killed\|oom" "$f" 2>/dev/null | sed 's/^/ALERT traceback/oom text in /'
  done
  [ "$running" -eq 0 ] && { echo "[$now] all sd_ jobs have left the queue - watcher stopping"; break; }
  sleep 1200
done
