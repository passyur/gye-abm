#!/bin/bash
# M8: run an experiment grid as a Slurm array. Task i of n runs cells i, i+n, i+2n, ...
# Finished cells are skipped, so resubmitting after a timeout carries on.
#
#   sbatch --array=0-63 hpc/grid.slurm                                   # main grid
#   GRID=configs/grids/sensitivity.yaml sbatch --array=0-31 hpc/grid.slurm
#   (the rerun: main2.yaml, sensitivity2.yaml and rl_seeds.yaml work the same way)
#   GRID=configs/grids/llm.yaml VLLM_URL_FILE=logs/vllm_url.txt \
#       sbatch --array=0-63%16 hpc/grid.slurm                            # needs vllm_server.slurm
#
# For grids with refit_behavioral, fit the models once first (array tasks would race):
#   uv run gye-grid configs/grids/sensitivity.yaml --prepare-only
# When the array is done:
#   uv run gye-grid "$GRID" --collect-only && make figures
#
# [PLACEHOLDER] partition, account, time and memory depend on the cluster.
#SBATCH --job-name=gye-grid
#SBATCH --array=0-63
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/grid_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 POLARS_MAX_THREADS=1
GRID="${GRID:-configs/grids/main.yaml}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
TASKS="${SLURM_ARRAY_TASK_COUNT:-1}"
JOBS="${SLURM_CPUS_PER_TASK:-8}"
RUNTIME=()

if [[ -n "${VLLM_URL_FILE:-}" ]]; then
    # the server job writes its address once it is up
    until [[ -s "$VLLM_URL_FILE" ]]; do sleep 10; done
    URL="$(cat "$VLLM_URL_FILE")"
    until curl -sf "$URL/models" > /dev/null; do sleep 10; done
    # one cache file and one process per task: the cache is a SQLite file
    RUNTIME=(--runtime "backend.llm.base_url=$URL"
             --runtime "backend.llm.cache_path=cache/llm_grid_$TASK.sqlite")
    JOBS=1
fi

uv run --frozen gye-grid "$GRID" --shard "$TASK/$TASKS" --jobs "$JOBS" --no-collect \
    ${RUNTIME[@]+"${RUNTIME[@]}"}
