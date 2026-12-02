#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 14
#SBATCH --mem=40G
#SBATCH -t 08:00:00
#SBATCH -J sd_x_A2all
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_x_A2all_%j.out
# EXPLORATORY variants (group "explore"): C0 A2 A24 on native capture-only and simulated WhatsApp; config configs/execution/c0_scaled_geometry.yaml; ALL 4260 images (extension of explore_A to the remaining 1760 images) of the
# seed-42 shuffled order; PSM 11 on every image, PSM 3 on the 30-image sensitivity subset. Resumable.
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
for attempt in 1 2 3; do
  EXTRA=""; [ $attempt -gt 1 ] && EXTRA="--retry-errors"
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM --output-dir outputs/smartdoc_qa/v2v3/explore_A \
    --group explore --variants A2 --conditions capture_only sim_whatsapp_2026 --pipeline-config configs/execution/c0_scaled_geometry.yaml --max-long-edge 0 --workers 14 \
    --sensitivity-ids outputs/smartdoc_qa/native_full/meta/sensitivity_ids.json $EXTRA && break
  echo "attempt $attempt ended non-zero; retrying"; sleep 10
done
echo FULL_DONE end=$(date)
