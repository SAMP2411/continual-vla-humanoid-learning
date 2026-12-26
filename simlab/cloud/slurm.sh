#!/bin/bash
#SBATCH --job-name=simulation-lab
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail
# Customize partition/account/venv according to university rules.
# Launch from repository root with a preconfigured CUDA-enabled Python environment.
: "${RUN_DIR:?Set RUN_DIR to a persistent shared filesystem path}"
args=(train --out "$RUN_DIR" --device cuda --strategy replay)
if [[ -f "$RUN_DIR/checkpoint.npz" ]]; then args+=(--resume); fi
python simlab/lab.py "${args[@]}"
