#!/bin/bash
#SBATCH --job-name=vla-latency
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --account=rc_general
#SBATCH --output=latency_%j.out
#SBATCH --error=latency_%j.err

# Submit from the project root:
#   sbatch runLatency.sh --checkpoint /path/to/baseline-checkpoint
#
# Uses one unpruned Pro checkpoint with a 24-block action head.
# Model adaptations apply in memory only.
# Run uv sync --frozen before submitting.

set -euo pipefail

usage() {
  cat <<'HELP'
Usage:
  sbatch runLatency.sh --checkpoint PATH [options]
  bash runLatency.sh --checkpoint PATH [options]  # allocated GPU

Required:
  --checkpoint PATH       Baseline checkpoint path, or folder inside checkpoints/

Options:
  --layers_dropped LIST   Quoted subset of "0 1 3 12" (default: all four)
  --output_dir PATH       New or empty results directory
  --num_warmup N          Warmup queries (default: 20)
  --num_iters N           Timed queries per repeat (default: 100)
  --repeats N             Timing repeats (default: 3)
  --seed N                Random seed (default: 7)
  --no_breakdown          Measure only end-to-end latency
  -h, --help              Show this help

Example:
  sbatch runLatency.sh --checkpoint LIBERO-Spatial-Pro
HELP
}

checkpoint=
layers_dropped="0 1 3 12"
output_dir=
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --checkpoint)
      checkpoint=${2:?--checkpoint needs a value}
      shift 2
      ;;
    --layers_dropped)
      layers_dropped=${2:?--layers_dropped needs a value}
      shift 2
      ;;
    --output_dir)
      output_dir=${2:?--output_dir needs a value}
      shift 2
      ;;
    --num_warmup|--num_iters|--repeats|--seed)
      extra_args+=("$1" "${2:?option needs a value}")
      shift 2
      ;;
    --no_breakdown)
      extra_args+=("$1")
      shift
      ;;
    *)
      echo "ERROR: unknown option $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "$checkpoint" ]]; then
  echo "ERROR: --checkpoint is required" >&2
  exit 1
fi

read -r -a ks <<< "$layers_dropped"

if [[ ${#ks[@]} -eq 0 ]]; then
  echo "ERROR: provide at least one layer count" >&2
  exit 1
fi

declare -A seen=()

for k in "${ks[@]}"; do
  case "$k" in
    0|1|3|12) ;;
    *)
      echo "ERROR: layer count must be 0, 1, 3, or 12; got $k" >&2
      exit 1
      ;;
  esac

  if [[ -n ${seen[$k]:-} ]]; then
    echo "ERROR: duplicate layer count $k" >&2
    exit 1
  fi

  seen[$k]=1
done

# Slurm runs a temporary copy of this script, so use its submit directory.
# For direct execution, locate the project beside this script.
PROJECT_ROOT=${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(dirname -- "${BASH_SOURCE[0]}")}}
cd "$PROJECT_ROOT"
PROJECT_ROOT=$PWD

BENCH="$PROJECT_ROOT/src/latency_bench"
REPO="$PROJECT_ROOT/src/EfficientVLATwelveLayerDrop"

for required in \
  "$PROJECT_ROOT/uv.lock" \
  "$PROJECT_ROOT/.venv/bin/python" \
  "$BENCH/bench_end_removal.py" \
  "$BENCH/summarize_end_removal.py" \
  "$REPO/prismatic/extern/hf/modeling_prismatic.py"; do
  if [[ ! -e "$required" ]]; then
    echo "ERROR: missing $required" >&2
    echo "Submit from the project root after running uv sync --frozen." >&2
    exit 1
  fi
done

export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null; then
  echo "ERROR: uv is not on PATH" >&2
  exit 1
fi

# Resolve checkpoint folder names inside checkpoints/ first.
# Other relative paths are resolved from the project root.
if [[ -d "$PROJECT_ROOT/checkpoints/$checkpoint" ]]; then
  checkpoint="$PROJECT_ROOT/checkpoints/$checkpoint"
fi

checkpoint=$(realpath -m -- "$checkpoint")

if [[ ! -f "$checkpoint/config.json" ]]; then
  echo "ERROR: checkpoint config.json not found in $checkpoint" >&2
  exit 1
fi

if [[ -z "$output_dir" ]]; then
  mkdir -p "$BENCH/results"
  output_dir=$(mktemp -d \
    "$BENCH/results/$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}_XXXXXX")
else
  output_dir=$(realpath -m -- "$output_dir")

  if [[ -e "$output_dir" && ! -d "$output_dir" ]]; then
    echo "ERROR: output path is not a directory: $output_dir" >&2
    exit 1
  fi

  mkdir -p "$output_dir"

  # Prevent mixing new results with files from an earlier run.
  if [[ -n "$(find "$output_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "ERROR: output directory must be empty: $output_dir" >&2
    exit 1
  fi
fi

export HF_HOME=${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO:$PROJECT_ROOT/src/EfficientVLA/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export DROP_POSITION=end
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

hostname
nvidia-smi

printf 'Checkpoint: %s\n' "$checkpoint"
printf 'Layers dropped: %s\n' "$layers_dropped"
printf 'Results: %s\n' "$output_dir"

# Each configuration gets a fresh Python process on the same allocated GPU.
# --no-sync uses the existing root uv environment without reinstalling packages.
for k in "${ks[@]}"; do
  uv run --project "$PROJECT_ROOT" --no-sync python \
    "$BENCH/bench_end_removal.py" \
    --repo_dir "$REPO" \
    --pretrained_checkpoint "$checkpoint" \
    --num_end_layers_drop "$k" \
    --output_json "$output_dir/end_removal_k$k.json" \
    "${extra_args[@]}"
done

uv run --project "$PROJECT_ROOT" --no-sync python \
  "$BENCH/summarize_end_removal.py" \
  --results_dir "$output_dir"

printf 'Benchmark complete. Results: %s\n' "$output_dir"
