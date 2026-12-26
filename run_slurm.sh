#!/bin/bash
#SBATCH --job-name=legacyflow
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out

set -eo pipefail

if [ -f "/shared/modules/init.sh" ]; then
  source /shared/modules/init.sh
fi

module purge
if [[ -e modules.txt ]]; then
  while IFS= read -r raw || [[ -n $raw ]]; do
    name=${raw%$'\r'}
    name="${name#"${name%%[![:space:]]*}"}"
    name="${name%"${name##*[![:space:]]}"}"
    [[ -z $name || $name == \#* ]] && continue
    module load "$name"
  done < modules.txt
else
  module load python/3.12-sci
fi
module list
threads="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"

echo "=== Host, Slurm Allocation & GPU Info ==="
echo "Host: $(hostname) | CPU: $(lscpu | awk -F: '/Model name/{gsub(/^[ \t]+/, "", $2); print $2; exit}')"
echo "Slurm alloc: CPUs=${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-?}} | Mem=${SLURM_MEM_PER_NODE:-?} MiB | GPUs=${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-?}} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
echo "Node cpuset: $(env -u OMP_NUM_THREADS nproc) logical CPUs ($(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)) | OMP/BLAS threads=${OMP_NUM_THREADS}"
numactl -s 2>/dev/null | awk '/^(policy|cpubind|membind):/{gsub(/[ \t]+$/, ""); printf "%s%s", (n++ ? " | " : "NUMA: "), $0} END{if (n) print ""}' || true
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv || true

echo "=== Running Public Evaluator ==="
python3 eval.py --solution solution.py --suite public --trials 5
