#!/bin/bash
#SBATCH -A research

#SBATCH -p u22
#SBATCH -c 6
#SBATCH --mem=17G
#SBATCH -t 04:00:00
#SBATCH -J sd_psm3_frozen_rev
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_psm3_frozenrev_%j.out
# PSM 3 on every image for the frozen C0 (native capture + simulated); reuses full_frozen records already written
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
for attempt in 1 2 3; do
  EXTRA=""; [ $attempt -gt 1 ] && EXTRA="--retry-errors"
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM --output-dir outputs/smartdoc_qa/v2v3/full_frozen \
    --group classical --variants C0 --conditions capture_only sim_whatsapp_2026 --pipeline-config configs/execution/c0_no_display_render.yaml --max-long-edge 0 --workers 6 --reverse --sensitivity-all $EXTRA && break
  echo "attempt $attempt ended non-zero; retrying"; sleep 10
done
echo FULL_DONE end=$(date)
