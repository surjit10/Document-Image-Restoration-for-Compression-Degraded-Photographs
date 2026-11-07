#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH -t 00:40:00
#SBATCH -J resume_test
#SBATCH -o /home2/shouryasarkar/slurm_logs/resume_test.out
# Interruption/resumption test: hard-kill the whole driver process group mid-run, then rerun.
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
R=outputs/smartdoc_qa/native_full/validation_resume
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim_validation
ARGS=(--dataset-root "$DS" --sim-root $SIM --output-dir $R --group classical --pipeline-config configs/execution/c0_no_display_render.yaml --workers 4 --limit 12)
echo "== run 1: hard kill after 75 s"; date
setsid python scripts/12_run_smartdoc_matrix.py "${ARGS[@]}" > $R.run1.log 2>&1 &
PGID=$!
sleep 75
kill -9 -- -$PGID 2>/dev/null; sleep 3
N1=$(find $R/records -name '*.json' 2>/dev/null | wc -l); T1=$(find $R/records -name '*.tmp' 2>/dev/null | wc -l)
BAD=0; for f in $(find $R/records -name '*.json'); do python -c "import json,sys;json.load(open('$f'))" 2>/dev/null || BAD=$((BAD+1)); done
echo "after kill: complete_records=$N1 leftover_tmp=$T1 unreadable_json=$BAD"
echo "== run 2: resume"; date
python scripts/12_run_smartdoc_matrix.py "${ARGS[@]}" > $R.run2.log 2>&1
grep -E "finished|resumed" $R.run2.log | tail -2
N2=$(find $R/records -name '*.json' | wc -l)
echo "after resume: complete_records=$N2 (expected 24)"
python - <<P
import json,glob
errs=[f for f in glob.glob("$R/records/*/*/*.json") if json.load(open(f)).get("error")]
print("records with errors:",len(errs))
P
echo RESUME_TEST_DONE
