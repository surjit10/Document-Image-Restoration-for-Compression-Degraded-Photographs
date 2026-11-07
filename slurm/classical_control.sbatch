#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 14
#SBATCH --mem=40G
#SBATCH -t 14:00:00
#SBATCH -J sd_cls_ctrl
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_cls_ctrl_%j.out
# RESOLUTION-MATCHED CONTROL (simulator resize, no JPEG) - SmartDoc-QA native-resolution matrix, classical group: baseline, C0, A1-A4 x {capture-only, simulated WhatsApp}.
# Measured optimum: 16 workers on 28 CPUs (peak total RSS 19.9 GB). Slurm bills ~2.9 GB per CPU, so mem=40G -> 14 CPUs; with 3 GPU shards (8 CPUs each) that is 38 of the 40-CPU per-user quota. Resumable.
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
M=outputs/smartdoc_qa/native_full/meta
OUT=outputs/smartdoc_qa/native_full/results
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
for attempt in 1 2 3; do
  EXTRA=""; [ $attempt -gt 1 ] && EXTRA="--retry-errors"
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM --output-dir $OUT --group classical \
    --pipeline-config configs/execution/c0_no_display_render.yaml --max-long-edge 0 --conditions resized_nojpeg_control --workers 12 \
    --sensitivity-ids $M/sensitivity_ids.json --save-image-ids $M/save_image_ids.json $EXTRA && break
  echo "attempt $attempt ended non-zero; retrying"; sleep 10
done
echo "CLASSICAL_CONTROL_DONE end=$(date)"
