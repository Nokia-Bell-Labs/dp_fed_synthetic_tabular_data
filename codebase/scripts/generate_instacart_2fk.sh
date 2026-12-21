#!/bin/bash
#SBATCH --job-name=generate-inst-2fk
##SBATCH --partition=<YOUR_CPU_PARTITION>
#SBATCH --gres=gpu:0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:10:00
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

python3 -m multi_fk_synthesis prepare \
    "${DATA_DIR}/instacart" \
    "${DATA_DIR}/Instacart-2FK" \
    --users 25000 --clients 5 --orders-cap 3 --items-cap 13 --seed 42 \
    --order-history "${DATA_DIR}/input_data/instacart/orders.csv"