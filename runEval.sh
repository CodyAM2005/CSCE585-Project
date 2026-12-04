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
#   sbatch runEval.sh --checkpoint <name> --layers_dropped <0|1|3|12> [--drop_position <middle|end>]
#
#   --checkpoint      folder name inside checkpoints/, or a path (required)
#   --layers_dropped  layers dropped in the checkpoint's model (required); selects the folder in src/:
#                     0 EfficientVLA, 1 EfficientVLALayerDrop,
#                     3 EfficientVLAManyLayerDrop, 12 EfficientVLATwelveLayerDrop
#   --drop_position   where the layers were dropped in training: middle or end (required unless 0 layers)
# Output: eval_logs/drop<layers>_<position>_chkpt<step>--<time>.log only. Latency is not profiled;
# use runLatency.sh for that.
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
layers_dropped=
drop_position=
extra_args=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint)     checkpoint=${2:?--checkpoint needs a value}; shift 2 ;;
    --layers_dropped) layers_dropped=${2:?--layers_dropped needs a value}; shift 2 ;;
    --drop_position)  drop_position=${2:?--drop_position needs a value}; shift 2 ;;
    *)                extra_args+=("$1"); shift ;;
  esac
done

if [[ -z $checkpoint ]]; then
  echo "ERROR: --checkpoint is required" >&2
  exit 1
fi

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

# Resolve paths before changing directory.
cd "$PROJECT_ROOT"
REPO_DIR=$SRC_DIR/$model
if [[ -d $CKPT_DIR/$checkpoint ]]; then
  checkpoint=$CKPT_DIR/$checkpoint
fi
checkpoint=$(realpath -m "$checkpoint")
eval_logs=$PROJECT_ROOT/eval_logs

# Checkpoint folders end in --<step>_chkpt; fall back to the folder name for any that don't.
checkpoint_name=$(basename "$checkpoint")

# A mismatched model can load without errors and give wrong results, so check what the name says.
# runTune.sh names contain drop<layers>[_<position>]_<time>; older end-drop names contain last_layerdrop.
if [[ $checkpoint_name =~ --(drop[0-9]+(_middle|_end)?)_[0-9]{8}_ && ${BASH_REMATCH[1]} != "$drop_name" ]]; then
  echo "ERROR: checkpoint is ${BASH_REMATCH[1]} but the options say $drop_name" >&2
  exit 1
fi
if [[ $checkpoint_name == *last_layerdrop* && $drop_position != end ]]; then
  echo "ERROR: checkpoint name says the last layers were dropped; use --drop_position end" >&2
  exit 1
fi

if [[ $checkpoint_name =~ --([0-9]+)_chkpt$ ]]; then
  checkpoint_name=chkpt${BASH_REMATCH[1]}
fi
run_name=${drop_name}_$checkpoint_name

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

# The eval also writes its own EVAL-*.txt copy of the log; send it to a scratch folder that is
# deleted when the job ends, so eval_logs holds only the .log below.
scratch_log_dir=$(mktemp -d)
trap 'rm -rf "$scratch_log_dir"' EXIT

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
  --local_log_dir "$scratch_log_dir" \
  --run_id_note "$run_name" \
  --profile_latency False \
  "${extra_args[@]}" \
  > "$eval_logs/$run_name--$current_time.log" <<< n
