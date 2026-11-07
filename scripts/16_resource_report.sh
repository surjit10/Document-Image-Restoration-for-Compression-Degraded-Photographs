#!/bin/bash
# Resources actually available to this process (run inside the Slurm job that will do the work).
# Usage: scripts/16_resource_report.sh <dataset-root> > report.txt
DS="${1:?dataset root}"
echo "== host"; hostname; date; echo "SLURM_JOB_ID=$SLURM_JOB_ID SLURM_CPUS_ON_NODE=$SLURM_CPUS_ON_NODE SLURM_MEM_PER_NODE=$SLURM_MEM_PER_NODE SLURM_JOB_GPUS=$SLURM_JOB_GPUS CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "== OS"; grep PRETTY_NAME /etc/os-release; uname -r
echo "== CPU (advertised by node)"; lscpu | grep -E "^(Model name|Socket|Core|Thread|CPU\(s\)|On-line|NUMA node\(s\))"
echo "nproc (visible to this process): $(nproc)"; echo "taskset affinity: $(taskset -cp $$ 2>/dev/null)"
echo "== memory (node)"; free -g | head -2
CG=$(awk -F: '{print $3}' /proc/self/cgroup | head -1); echo "cgroup path: $CG"
for f in memory.max memory.high memory.current cpu.max cpuset.cpus.effective; do echo -n "$f: "; cat /sys/fs/cgroup$CG/$f 2>/dev/null || echo n/a; done
echo "== GPU"; nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap --format=csv 2>&1; nvidia-smi | grep "CUDA Version"
echo "== disk"; df -h /tmp "$DS" "$HOME" 2>/dev/null
echo "== I/O: read 300 dataset JPEGs from the dataset filesystem"
LIST=$(mktemp); find "$DS/Captured_Images/Samsung_phone/Images" -name '*.jpg' -print0 | head -z -n 300 > "$LIST"
echo "bytes: $(xargs -0 -a "$LIST" stat -c %s | paste -sd+ | bc)"
( time (xargs -0 -a "$LIST" cat > /dev/null) ) 2>&1 | grep real; rm -f "$LIST"
echo "== I/O: write 1 GiB to node-local /tmp"
( time (dd if=/dev/zero of=/tmp/dip_io_test.$$ bs=4M count=256 conv=fdatasync 2>&1 | tail -1) ) 2>&1 | grep -E "copied|real"; rm -f /tmp/dip_io_test.$$
