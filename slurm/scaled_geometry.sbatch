#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 16
#SBATCH --mem=46G
#SBATCH -t 10:00:00
#SBATCH -J sd_scaled
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_scaled_%j.out
# Scale-normalised geometry (working long edge 1600; page detected at both scales), C0 on the NATIVE capture-only
# condition, all 4260 images, PSM 11 + PSM 3. Starts when the V2/V3/frozen jobs release CPUs. Resumable.
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
for attempt in 1 2 3; do
  EXTRA=""; [ $attempt -gt 1 ] && EXTRA="--retry-errors"
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM --output-dir outputs/smartdoc_qa/v2v3/full_scaled \
    --group classical --variants C0 --conditions capture_only --pipeline-config configs/execution/c0_scaled_geometry.yaml \
    --max-long-edge 0 --workers 16 --sensitivity-all $EXTRA && break
  echo "attempt $attempt ended non-zero; retrying"; sleep 10
done
echo FULL_DONE end=$(date)
