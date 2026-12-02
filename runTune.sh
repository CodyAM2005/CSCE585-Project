#!/bin/bash
#SBATCH --job-name=vla-adapter-finetune-specific-dataset
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --account=rc_general
#SBATCH --output=src/EfficientVLA/hpc_logs/runTune_%j.out
#SBATCH --error=src/EfficientVLA/hpc_logs/runTune_%j.err

# Fine-tunes the base (full-depth) VLA-Adapter model on LIBERO-Spatial. Submit from the project root:
#   sbatch runTune.sh
# Extra arguments go to finetune.py and override the values below, e.g. --max_steps 20

set -euo pipefail

# Slurm runs a copy of this script, so locate the project from the submit directory.
PROJECT_ROOT=${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
if [[ ! -f $PROJECT_ROOT/uv.lock || ! -d $PROJECT_ROOT/src/EfficientVLA ]]; then
  echo "ERROR: run this from the project root (got $PROJECT_ROOT)" >&2
  exit 1
fi
SRC_DIR=$PROJECT_ROOT/src
CKPT_DIR=$PROJECT_ROOT/checkpoints
REPO_DIR=$SRC_DIR/EfficientVLA
export PATH=$HOME/.local/bin:$PATH   # default uv install location
export HF_HOME=${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}

# finetune.py opens pretrained_models/configs/config.json relative to the working directory.
cd "$REPO_DIR"
mkdir -p logs "$CKPT_DIR"

data_name=libero_spatial_no_noops
VLM_PATH=pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b

for required in \
  "$PROJECT_ROOT/.venv/bin/torchrun" \
  "$VLM_PATH/config.json" \
  "$VLM_PATH/checkpoints/step-020792-epoch-01-loss=0.5268.pt" \
  "libero_rlds/$data_name/1.0.0/dataset_info.json"; do
  if [[ ! -e $required ]]; then
    echo "ERROR: missing $required" >&2
    exit 1
  fi
done

hostname
nvidia-smi

current_time=$(date +%Y%m%d_%H%M%S)

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

# Full dataset: all 10 tasks, so no task filter. Setting IDs here would also import LIBERO, which
# prompts for input on first use and would fail in a batch job without ~/.libero/config.yaml.
unset KEEP_TASK_IDS

# --project: otherwise uv picks up src/EfficientVLA/pyproject.toml instead of the root one.
# --no-sync: use the environment as installed; don't touch it from inside a job.
uv run --project "$PROJECT_ROOT" --no-sync torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vlm_path "$VLM_PATH" \
  --config_file_path pretrained_models/configs \
  --data_root_dir libero_rlds \
  --dataset_name $data_name \
  --run_root_dir "$CKPT_DIR" \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio True \
  --use_lora True \
  --use_fz False \
  --use_minivlm True \
  --image_aug True \
  --num_steps_before_decay 200000 \
  --max_steps 200005 \
  --save_freq 10000 \
  --save_latest_checkpoint_only False \
  --merge_lora_during_training True \
  --batch_size 8 \
  --grad_accumulation_steps 2 \
  --learning_rate 2e-4 \
  --lora_rank 64 \
  --use_pro_version True \
  --wandb_entity "vla-adapter" \
  --wandb_project "$data_name" \
  --run_id_note VLA-Adapter--${data_name}_A100_Full_Dataset--$current_time \
  "$@" \
  > logs/VLA-Adapter--${data_name}_A100_Full_Dataset--$current_time.log
