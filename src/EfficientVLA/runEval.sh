#!/bin/bash
#SBATCH --job-name=vla-adapter
#SBATCH --partition=gpu-A100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --account=rc_general
#SBATCH --output=/work/%u/vla-adapter/CSCE585-Project/src/EfficientVLA/hpc_logs/qwt_%j/accuracy.out
#SBATCH --error=/work/%u/vla-adapter/CSCE585-Project/src/EfficientVLA/hpc_logs/qwt_%j/log.err

set -euo pipefail

source /home/apps/anaconda/3.12/etc/profile.d/conda.sh
conda activate vla-adapter

# --- Project layout: batch scripts live in <root>/src/<repo>, all checkpoints in <root>/checkpoints
PROJECT_ROOT=${PROJECT_ROOT:-/work/$USER/vla-adapter/CSCE585-Project}
SRC_DIR=$PROJECT_ROOT/src
CKPT_DIR=$PROJECT_ROOT/checkpoints
REPO_DIR=$SRC_DIR/EfficientVLA
cd "$REPO_DIR"
mkdir -p eval_logs

hostname
nvidia-smi

export PYTHONPATH=${PYTHONPATH:-}:$SRC_DIR/EfficientVLA/LIBERO
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

export KEEP_TASK_IDS="7,1,6,2,0"

python experiments/robot/libero/run_libero_eval.py \
   --use_proprio True \
   --num_images_in_input 2 \
   --use_film False \
   --pretrained_checkpoint "$CKPT_DIR/configs+libero_spatial_no_noops+b16+lr-0.0002+lora-r64+dropout-0.0--image_aug--VLA-Adapter--libero_spatial_no_noops_A100_Specific_Dataset--20261114_132848--40000_chkpt" \
   --task_suite_name libero_spatial \
   --task_ids "$KEEP_TASK_IDS" \
   --use_pro_version True \
   > eval_logs/Spatial_A100_full_model_half_dataset--chkpt.log 