#!/bin/bash
#SBATCH -A cvit
#SBATCH --gres=gpu:1
#SBATCH -p u22
#SBATCH -c 10
#SBATCH --mem=29G
#SBATCH -t 07:00:00
#SBATCH -J sd_v2_cvit
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_v2cvit_%j.out
# HELPER on the cvit account (CPU work on a GPU node; the GPU is unused): reverse-order second worker for the V2 run. SmartDoc-QA native: C0 only, all 4260 images (seed-42 shuffled order), PSM 3 scored on every image. Pipeline config: configs/smoke_test_c0_v2.yaml. Resumable.
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
for attempt in 1 2 3; do
  EXTRA=""; [ $attempt -gt 1 ] && EXTRA="--retry-errors"
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM --output-dir outputs/smartdoc_qa/v2v3/full_v2 \
    --group classical --variants C0 --conditions capture_only sim_whatsapp_2026 --pipeline-config configs/smoke_test_c0_v2.yaml --max-long-edge 0 --workers 9 --reverse --sensitivity-all $EXTRA && break
  echo "attempt $attempt ended non-zero; retrying"; sleep 10
done
echo FULL_DONE end=$(date)
