#!/bin/bash
#SBATCH --job-name=vla-adapter-eval
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --account=rc_general
#SBATCH --output=src/EfficientVLA/hpc_logs/runEval_%j.out
#SBATCH --error=src/EfficientVLA/hpc_logs/runEval_%j.err

# Evaluates a checkpoint on LIBERO-Spatial. Submit from the project root:
#   sbatch runEval.sh --checkpoint <name> [--model <repo>] [--eval_logs <dir>]
#
#   --checkpoint  folder name inside checkpoints/, or a path (required)
#   --model       folder in src/ the checkpoint was trained with (default: EfficientVLA)
#   --eval_logs   output directory (default: src/<model>/eval_logs)
# Extra arguments go to run_libero_eval.py and override the values below, e.g. --task_ids 7,1,6,2,0

set -euo pipefail

# Slurm runs a copy of this script, so locate the project from the submit directory.
PROJECT_ROOT=${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
if [[ ! -f $PROJECT_ROOT/uv.lock || ! -d $PROJECT_ROOT/src/EfficientVLA ]]; then
  echo "ERROR: run this from the project root (got $PROJECT_ROOT)" >&2
  exit 1
fi
SRC_DIR=$PROJECT_ROOT/src
CKPT_DIR=$PROJECT_ROOT/checkpoints
export PATH=$HOME/.local/bin:$PATH   # default uv install location
export HF_HOME=${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}

checkpoint=
model=EfficientVLA
eval_logs=
extra_args=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint) checkpoint=${2:?--checkpoint needs a value}; shift 2 ;;
    --model)      model=${2:?--model needs a value}; shift 2 ;;
    --eval_logs)  eval_logs=${2:?--eval_logs needs a value}; shift 2 ;;
    *)            extra_args+=("$1"); shift ;;
  esac
done

if [[ -z $checkpoint ]]; then
  echo "ERROR: --checkpoint is required" >&2
  exit 1
fi

# Resolve paths before changing directory.
cd "$PROJECT_ROOT"
REPO_DIR=$SRC_DIR/$model
if [[ -d $CKPT_DIR/$checkpoint ]]; then
  checkpoint=$CKPT_DIR/$checkpoint
fi
checkpoint=$(realpath -m "$checkpoint")
eval_logs=$(realpath -m "${eval_logs:-$REPO_DIR/eval_logs}")

for required in \
  "$PROJECT_ROOT/.venv/bin/python" \
  "$REPO_DIR/experiments/robot/libero/run_libero_eval.py" \
  "$checkpoint/config.json"; do
  if [[ ! -e $required ]]; then
    echo "ERROR: missing $required" >&2
    exit 1
  fi
done

# The eval syncs model code from ./prismatic into the checkpoint, so run from the model's repo.
cd "$REPO_DIR"
mkdir -p "$eval_logs"

hostname
nvidia-smi

current_time=$(date +%Y%m%d_%H%M%S)

# The environment has EfficientVLA installed; put the selected model's code ahead of it.
export PYTHONPATH=$REPO_DIR:$SRC_DIR/EfficientVLA/LIBERO${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

# --project/--no-sync: use the root environment as installed, as in runTune.sh.
# <<< n: LIBERO asks about a custom dataset path on first use; answer no.
uv run --project "$PROJECT_ROOT" --no-sync python experiments/robot/libero/run_libero_eval.py \
  --use_proprio True \
  --num_images_in_input 2 \
  --use_film False \
  --pretrained_checkpoint "$checkpoint" \
  --task_suite_name libero_spatial \
  --use_pro_version True \
  --local_log_dir "$eval_logs" \
  "${extra_args[@]}" \
  > "$eval_logs/$(basename "$checkpoint")--$current_time.log" <<< n
