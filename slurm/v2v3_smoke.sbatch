#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 6
#SBATCH --mem=17G
#SBATCH -t 01:30:00
#SBATCH -J sd_v3smoke
#SBATCH -o /home2/shouryasarkar/slurm_logs/sd_v3smoke_%j.out
# Smoke test of the V2/V3 schemas on 12 SmartDoc images (C0 only, all three conditions).
export PATH=/home2/shouryasarkar/envs/dip311/bin:$PATH
export OMP_NUM_THREADS=1
cd /home2/shouryasarkar/dip-document-restoration
DS=/home2/shouryasarkar/data/smartdoc_qa_raw/"Dataset SmartDoc-QA"
SIM=/home2/shouryasarkar/data/smartdoc_qa_sim
for V in v2 v3; do
  python scripts/12_run_smartdoc_matrix.py --dataset-root "$DS" --sim-root $SIM \
    --output-dir outputs/smartdoc_qa/v2v3/smoke_$V --group classical --variants C0 \
    --conditions capture_only sim_whatsapp_2026 resized_nojpeg_control \
    --pipeline-config configs/smoke_test_c0_$V.yaml --max-long-edge 0 --workers 5 --limit 12 --sensitivity-all
done
echo SMOKE_DONE
