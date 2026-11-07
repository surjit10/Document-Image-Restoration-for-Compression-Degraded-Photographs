#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH --exclude=gnode066
#SBATCH -c 5
#SBATCH --mem=20G
#SBATCH -t 20:00:00
#SBATCH --array=0-2
#SBATCH -J sd_lrn_ctrl
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_lrn_ctrl_%A_%a.out
# RESOLUTION-MATCHED CONTROL (simulator resize, no JPEG) - SmartDoc-QA native-resolution matrix, learned group: C3 (FBCNN), C4 (DE-GAN), C34 x both conditions, on one GPU per shard.
# 4 workers share the GPU (measured: 3 workers -> 61% mean GPU utilisation, 6.5 GiB peak VRAM on a GTX 1080 Ti). Resumable.
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
cd /home2/shouryasarkar/dip-document-restoration
M=outputs/smartdoc_qa/native_full/meta
OUT=outputs/smartdoc_qa/native_full/results
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
echo "host=$(hostname) job=$SLURM_JOB_ID shard=$SLURM_ARRAY_TASK_ID/3 start=$(date)"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "CUDA unavailable on $(hostname); requeueing"; scontrol requeue $SLURM_JOB_ID; exit 0; }
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw --format=csv -l 30 > $OUT/gpu_utilization_control_shard${SLURM_ARRAY_TASK_ID}_job${SLURM_JOB_ID}.csv &
SMI=$!
for attempt in 1 2 3; do
  EXTRA=""; [ $attempt -gt 1 ] && EXTRA="--retry-errors"
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM --output-dir $OUT --group learned \
    --models-config configs/models_gpu.yaml --use-gpu --pipeline-config configs/execution/c0_no_display_render.yaml \
    --max-long-edge 0 --conditions resized_nojpeg_control --workers 4 --shard $SLURM_ARRAY_TASK_ID/3 \
    --sensitivity-ids $M/sensitivity_ids.json --save-image-ids $M/save_image_ids.json $EXTRA && break
  echo "attempt $attempt ended non-zero; retrying"; sleep 10
done
kill $SMI
echo "LEARNED_CONTROL_SHARD_DONE end=$(date)"
