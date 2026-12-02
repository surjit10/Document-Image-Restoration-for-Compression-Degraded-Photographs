#!/bin/bash
#SBATCH -A cvit
#SBATCH --gres=gpu:1
#SBATCH -p u22
#SBATCH -c 10
#SBATCH --mem=29G
#SBATCH -t 05:00:00
#SBATCH -J sd_x_C
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_x_C_%j.out
# EXPLORATORY: classical shadow removal (median background, kernel up to 151) + CLAHE contrast enhancement, scale-normalised geometry.
# C0 and A4 (no binarisation) on native capture-only and simulated WhatsApp; first 1500 images; CPU work on a cvit GPU node (GPU unused).
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
for attempt in 1 2 3; do
  EXTRA=""; [ $attempt -gt 1 ] && EXTRA="--retry-errors"
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM --output-dir outputs/smartdoc_qa/v2v3/explore_C \
    --group explore --variants C0 A4 --conditions capture_only sim_whatsapp_2026 --pipeline-config configs/execution/c0_scaled_shadow_clahe.yaml \
    --max-long-edge 0 --workers 10 --sensitivity-ids outputs/smartdoc_qa/native_full/meta/sensitivity_ids.json --limit 1500 $EXTRA && break
  echo "attempt $attempt ended non-zero; retrying"; sleep 10
done
echo FULL_DONE end=$(date)
