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

# Fine-tunes a VLA-Adapter model on LIBERO-Spatial. Submit from the project root:
#   sbatch runTune.sh --layers_dropped <0|1|3|12> [--drop_position <middle|end>]
#
#   --layers_dropped  number of layers to drop (required); selects the folder in src/:
#                     0 EfficientVLA, 1 EfficientVLALayerDrop,
#                     3 EfficientVLAManyLayerDrop, 12 EfficientVLATwelveLayerDrop
#   --drop_position   which layers to drop: middle or end (required unless 0 layers)
# Output: checkpoints/<run settings>--drop<layers>_<position>_<time>--<step>_chkpt, log in src/<model>/logs.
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
export PATH=$HOME/.local/bin:$PATH   # default uv install location
export HF_HOME=${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}

layers_dropped=
drop_position=
extra_args=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --layers_dropped) layers_dropped=${2:?--layers_dropped needs a value}; shift 2 ;;
    --drop_position)  drop_position=${2:?--drop_position needs a value}; shift 2 ;;
    *)                extra_args+=("$1"); shift ;;
  esac
done

# Each model folder drops a fixed number of layers.
case $layers_dropped in
  0)  model=EfficientVLA ;;
  1)  model=EfficientVLALayerDrop ;;
  3)  model=EfficientVLAManyLayerDrop ;;
  12) model=EfficientVLATwelveLayerDrop ;;
  *)  echo "ERROR: --layers_dropped must be 0, 1, 3 or 12 (got '$layers_dropped')" >&2; exit 1 ;;
esac

# The model code reads DROP_POSITION. With nothing dropped there is no position to choose.
if [[ $layers_dropped == 0 ]]; then
  if [[ -n $drop_position ]]; then
    echo "ERROR: --drop_position does not apply to --layers_dropped 0" >&2
    exit 1
  fi
  unset DROP_POSITION
  drop_name=drop0
else
  if [[ $drop_position != middle && $drop_position != end ]]; then
    echo "ERROR: --drop_position must be middle or end (got '$drop_position')" >&2
    exit 1
  fi
  export DROP_POSITION=$drop_position
  drop_name=drop${layers_dropped}_$drop_position
fi
REPO_DIR=$SRC_DIR/$model

# finetune.py opens pretrained_models/configs/config.json relative to the working directory.
cd "$REPO_DIR"
mkdir -p logs "$CKPT_DIR"

data_name=libero_spatial_no_noops
# The base VLM and dataset are shared by all models and live in EfficientVLA.
VLM_PATH=$SRC_DIR/EfficientVLA/pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b
DATA_DIR=$SRC_DIR/EfficientVLA/libero_rlds

for required in \
  "$PROJECT_ROOT/.venv/bin/torchrun" \
  "$VLM_PATH/config.json" \
  "$VLM_PATH/checkpoints/step-020792-epoch-01-loss=0.5268.pt" \
  "$REPO_DIR/vla-scripts/finetune.py" \
  "$DATA_DIR/$data_name/1.0.0/dataset_info.json"; do
  if [[ ! -e $required ]]; then
    echo "ERROR: missing $required" >&2
    exit 1
  fi
done

hostname
nvidia-smi

current_time=$(date +%Y%m%d_%H%M%S)
run_name=${drop_name}_$current_time

# The environment has EfficientVLA installed; put the selected model's code ahead of it.
export PYTHONPATH=$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}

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
  --data_root_dir "$DATA_DIR" \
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
  --run_id_note "$run_name" \
  "${extra_args[@]}" \
  > "logs/$run_name.log"
