#!/bin/bash
#SBATCH --job-name=vla-adapter-end-removal-latency
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --account=rc_general
#SBATCH --output=/work/iattmore/CSCE585proj/V2/CSCE585-Project/latency_bench/end_removal_%j.out
#SBATCH --error=/work/iattmore/CSCE585proj/V2/CSCE585-Project/latency_bench/end_removal_%j.err

# Latency benchmark for END removal (drop 0 / 1 / 3 final LLM layers).
# All three configs run back-to-back in ONE job so they share the same GPU/node.
# Read-only w.r.t. the experiment repos and checkpoints (see bench_end_removal.py docstring).

set -euo pipefail

source /home/apps/anaconda/3.12/etc/profile.d/conda.sh
conda activate vla-adapter

ROOT=/work/iattmore/CSCE585proj/V2/CSCE585-Project
BENCH=$ROOT/latency_bench
OUT=$BENCH/results/$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

hostname
nvidia-smi

export PYTHONDONTWRITEBYTECODE=1   # don't drop __pycache__ into repos that running jobs are using
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

# --- Checkpoints: VERIFY these before submitting. Each must have been trained with the matching repo
# --- (action-head block count = 24 - k is checked at runtime). Weights don't affect latency, but the
# --- action head shape and hidden-state slicing must match.
CKPT=$ROOT/EfficientVLA/outputs/LIBERO-Spatial-Pro

COMMON="--task_suite_name libero_spatial --num_warmup 20 --num_iters 100 --repeats 3"

run() {  # $1=k  $2=repo  $3=checkpoint
  cd "$BENCH"   # never cd into the experiment repos
  python bench_end_removal.py \
    --num_end_layers_drop "$1" \
    --repo_dir "$ROOT/$2" \
    --pretrained_checkpoint "$3" \
    --output_json "$OUT/end_removal_k$1.json" \
    $COMMON
}

run 0 EfficientVLATwelveLayerDrop "$CKPT"
run 1 EfficientVLATwelveLayerDrop "$CKPT"
run 3 EfficientVLATwelveLayerDrop "$CKPT"
run 12 EfficientVLATwelveLayerDrop "$CKPT"

python "$BENCH/summarize_end_removal.py" --results_dir "$OUT"
