#!/bin/bash
#SBATCH --job-name=run_california_full
##SBATCH --partition=<YOUR_GPU_PARTITION>
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%j.log

set -euo pipefail

# Submit with sbatch from the codebase root so logs/%j.log resolves there.
CODEBASE_DIR="${CODEBASE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
PROJECT_DIR="${CODEBASE_DIR}/src"
DATA_DIR="${CODEBASE_DIR}/../data"
PYTHON_BIN="python3"

source "${HOME}/miniforge3/etc/profile.d/conda.sh"
conda activate MLenv

cd "${PROJECT_DIR}"

export PYTHONUNBUFFERED=1
# python3 -m main.implementation run-experiment --config "${PROJECT_DIR}/configs/california-full-original.json"
# python3 -m main.implementation run-experiment --config "${PROJECT_DIR}/configs/california-full-federated-central.json"
python3 -m main.implementation run-experiment --config "${PROJECT_DIR}/configs/california-full-federated-local.json"

## NON-DP BASELINE ##
# python3 -m non_dp run-experiment --config "${PROJECT_DIR}/configs/california-full-nondp.json"
