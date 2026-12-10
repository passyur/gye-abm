#!/bin/bash
# M8: serve an open-weight model with vLLM on a GPU node for the LLM grid.
# Writes its address to logs/vllm_url.txt, which hpc/grid.slurm reads.
#
#   sbatch hpc/vllm_server.slurm
#   MODEL=Qwen/Qwen3-4B sbatch --gres=gpu:1 hpc/vllm_server.slurm
#
# Needs a `vllm` command (module, container or its own environment; it is not a
# dependency of this repo) and the weights in the cluster's Hugging Face cache.
# The model must match configs/grids/llm.yaml. Cancel the job when the grid is done.
#
# [PLACEHOLDER] GPU type and count, partition, account, time, model.
#SBATCH --job-name=gye-vllm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/vllm_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
MODEL="${MODEL:-Qwen/Qwen3-30B-A3B}"
PORT="${PORT:-8000}"
URL_FILE="${VLLM_URL_FILE:-logs/vllm_url.txt}"

rm -f "$URL_FILE"
trap 'rm -f "$URL_FILE"' EXIT
echo "http://$(hostname):$PORT/v1" > "$URL_FILE"
# No API key: reachable by anyone on the cluster network. Set --api-key and
# OPENAI_API_KEY if your site needs that.
vllm serve "$MODEL" --port "$PORT" --max-model-len 4096
