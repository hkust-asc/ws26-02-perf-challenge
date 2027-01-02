#!/usr/bin/env bash
#SBATCH --job-name=lf-compare
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus-per-node=v100_pcie:1
#SBATCH --time=00:05:00
#SBATCH --output=legacyflow-%j.out
set -eo pipefail
: "${SLURM_JOB_ID:?From the repository root use sbatch submissions/KyleFan2007/check_cluster.sh}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
dir=submissions/KyleFan2007
test -f eval.py && test -f "$dir/solution.py" || { echo 'Use the repository root.' >&2; exit 1; }
if [[ -f /shared/modules/init.sh ]]; then source /shared/modules/init.sh; fi
module purge
while IFS= read -r name || [[ -n $name ]]; do
    [[ -z "$name" || "$name" == \#* ]] || module load "$name"
done < "$dir/modules.txt"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,pci.bus_id,power.limit --format=csv
seed="${1:-192741}"
python3 eval.py --solution "$dir/solution.py" --suite public --trials 5
python3 "$dir/lf_verify.py" --stress --seed "$seed"
python3 "$dir/lf_verify.py" --stress --seed "$seed" --double-grid
python3 "$dir/lf_verify.py" --stress --seed "$seed" --fp64
