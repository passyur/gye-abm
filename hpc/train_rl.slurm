#!/bin/bash
# M7: train the RL backend on HPC, one array task per training seed.
#
#   sbatch hpc/train_rl.slurm                                  # seeds 0-2, defaults
#   sbatch --array=0-4 hpc/train_rl.slurm                      # five training seeds
#   PPO_CONFIG=configs/train/ppo_small.yaml PPO_ARGS="-o iterations=600" sbatch hpc/train_rl.slurm
#
# CPU only: the policies are small MLPs and the cost is in simulating rollouts,
# which run in parallel worker processes (one per CPU).
# Afterwards: uv run python analysis/rl_eval.py -c "$PPO_CONFIG"
#
# [PLACEHOLDER] partition, account, time and memory depend on the cluster.
#SBATCH --job-name=gye-rl
#SBATCH --array=0-2
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_rl_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 POLARS_MAX_THREADS=1
PPO_CONFIG="${PPO_CONFIG:-configs/train/ppo_small.yaml}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

uv sync --frozen
# shellcheck disable=SC2086  # PPO_ARGS is a list of -o key=value overrides
uv run python train/train_rl.py -c "$PPO_CONFIG" --train-seed "$SEED" \
    -o "workers=$WORKERS" ${PPO_ARGS:-}
