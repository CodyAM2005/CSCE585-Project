# How Many Latent Layers Are Enough? Exploring the Impact of Latent Depth in VLAs  

## Final Presentation Link: https://youtu.be/cPVTzmIkHxc

## Group Info  
- Cody Miller   
  - Email: codyam@email.sc.edu  
- Ian Attmore  
  - Email: iattmore@email.sc.edu  
- Dave Ringler  
  - Email: dringler@email.sc.edu  

## Project Summary/Abstract  
### A short summary of the project (3–5 sentences maximum).  

Vision-Language-Action (VLA) models for robot control typically bolt a large pretrained LLM backbone onto a vision encoder and action head, but it is unclear how much of that backbone's depth is actually needed for a given manipulation task. This project replicates VLA-Adapter (Wang et al., 2025), a tiny-scale VLA built on a Qwen2.5-0.5B backbone, on the LIBERO manipulation benchmark, then conducts an ablation that removes the final 1, 3, and 12 decoder layers (of 24) and re-trains a matching action head for each configuration. We evaluate the resulting task success rate alongside inference latency, and built a dedicated benchmarking tool to measure the latency impact of genuinely removing layers versus the eval-time hidden-state slicing the naive implementation uses, since the latter executes every layer regardless of how many are "dropped." The goal is to characterize the performance/efficiency tradeoff as latent depth is reduced, and determine how many layers are actually necessary for this class of task.

## Problem Description  
- Problem description: VLA models deploy LLM backbones with many decoder layers inherited from language pretraining, but it is unknown how many of those layers are necessary once the model is fine-tuned for a narrower robotic control task. We quantify this by removing the final *k* decoder layers of VLA-Adapter's Qwen2.5-0.5B backbone for k ∈ {1, 3, 12}, re-training the action head for each *k*, and measuring the resulting task success rate and inference latency relative to the unpruned (k=0) baseline.
- Motivation  
  - Robot control is often latency- and compute-constrained (real-time actuation on embedded/edge hardware), so a shallower backbone that preserves task performance would directly reduce inference cost without a smaller/retrained-from-scratch model.
  - Every task gets the same model depth, whether it’s “pick up the bowl” or a long multi-step task
  - Measuring this directly, rather than assuming layer count scales with performance, gives a principled way to decide how much of a pretrained backbone a given deployment target actually needs to keep.
- Challenges  
  - The straightforward way to "drop" layers — slicing off the last *k* hidden states before the action head — does not actually skip executing those layers in the underlying LLM forward pass, so it produces zero real latency savings; isolating the true effect of removal required building a separate benchmark that patches the model to truly skip layers and verifies the result is numerically equivalent to the naive approach.
  - Each value of *k* changes the number of decoder hidden states available to the action head, so each configuration needs its own re-trained action head and checkpoint rather than reusing one model across all k values — multiplying the training cost of the ablation by the number of configurations tested.
  - Training and evaluating four full model variants (k=0, 1, 3, 12) plus running LIBERO benchmark rollouts for each is computationally expensive, requiring access to shared HPC/cloud GPU resources, which constrained how many configurations could be tested within the project timeline.

## Contribution  
### [`Replication of existing work`], [`Extension of existing work`] 

We use "VLA-Adapter: An Effective Paradigm for Tiny-Scale Vision-Language-Action Model" (https://arxiv.org/abs/2509.09372) as our baseline and study how many LLM layers its policy needs:
- Removed the features of 1, 3, and 12 middle LLM layers from the policy's inputs (the backbone still runs all 24 layers), and truncated the final 1, 3, and 12 backbone layers.
- Measured task success on LIBERO-Spatial (10 tasks, 50 episodes per task) for every configuration, and measured median inference latency for final-layer truncation.

## References  
### Included as a `references.bib` file in the repository root.  

---

## Dependencies

- A Slurm cluster with CUDA GPUs; we used the UofSC HPC (A100 partition)
- Python 3.10
- [uv](https://docs.astral.sh/uv/)
- PyTorch 2.2.0 (CUDA 12.1) and flash-attn 2.7.4.post1
- transformers 4.40.1
- TensorFlow 2.15.0
- LIBERO, robosuite 1.4.1 and MuJoCo 3.7.0 (simulated evaluation)

`uv sync` installs Python and the packages above. The full list is in `pyproject.toml`, with exact versions in `uv.lock`.

## Directory Structure

```
CSCE585-Project/
├── src/
│   ├── EfficientVLA/                 # baseline VLA-Adapter, no layers dropped; also holds the shared base VLM, dataset and LIBERO
│   ├── EfficientVLALayerDrop/        # drops 1 layer (middle or end)
│   ├── EfficientVLAManyLayerDrop/    # drops 3 layers (middle or end)
│   ├── EfficientVLATwelveLayerDrop/  # drops 12 layers (middle or end)
│   └── latency_bench/                # latency benchmark: ignoring layer outputs vs. removing the layers
├── data/                             # result CSVs used for the plots (manually scribed from evaluation logs)
├── figures/                          # plots created by plot_results.py
├── docs/                             # final report, proposal, and presentations
├── checkpoints/                      # trained checkpoints (not tracked in git)
├── eval_logs/                        # evaluation logs, created by runEval.sh
├── runTune.sh                        # Slurm script for training
├── runEval.sh                        # Slurm script for evaluation
├── runLatency.sh                     # Slurm script for latency benchmarking
├── plot_results.py                   # plots the results in data/
├── pyproject.toml                    # project dependencies
├── references.bib                    # BibTeX for all references used in the project
├── uv.lock                           # exact dependency versions
└── README.md
```

## How to Run

These steps assume a Slurm cluster such as the UofSC HPC. On another cluster, change the `#SBATCH` partition and account in `runTune.sh`, `runEval.sh` and `runLatency.sh`. Run everything from the project root unless noted.

### 1. Setup

```bash
git clone --recurse-submodules https://github.com/CodyAM2005/CSCE585-Project.git
cd CSCE585-Project
curl -LsSf https://astral.sh/uv/install.sh | sh     # skip if uv is installed
export PATH=$HOME/.local/bin:$PATH
export UV_CACHE_DIR=/work/$USER/.uv_cache           # keeps large files out of /home
export UV_LINK_MODE=copy
uv sync --frozen
export HF_HOME=$PWD/.cache/huggingface

# Base VLM (2.6 GB)
uv run --no-sync hf download Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b \
  config.json "checkpoints/step-020792-epoch-01-loss=0.5268.pt" \
  --local-dir src/EfficientVLA/pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b

# LIBERO-Spatial dataset
uv run --no-sync hf download openvla/modified_libero_rlds --repo-type dataset \
  --include "libero_spatial_no_noops/*" --local-dir src/EfficientVLA/libero_rlds

# Trained checkpoints
uv run --no-sync hf download CodyAM/CSCE585-Project \
  --local-dir checkpoints
```

### 2. Train

```bash
sbatch runTune.sh --layers_dropped <0|1|3|12> --drop_position <middle|end>
```

Omit `--drop_position` when `--layers_dropped` is 0. Checkpoints are saved to `checkpoints/` every 10,000 steps, and the log goes to `src/<model>/logs/`. Extra arguments are passed to `finetune.py`, e.g. `--max_steps 20`.

### 3. Evaluate

```bash
sbatch runEval.sh --checkpoint <checkpoint_folder> --layers_dropped <0|1|3|12> --drop_position <middle|end>
```

`<checkpoint_folder>` is a folder name inside `checkpoints/`, or a path. `--layers_dropped` and `--drop_position` must match the values used in training; omit `--drop_position` when `--layers_dropped` is 0. Logs go to `eval_logs/`. Extra arguments are passed to `run_libero_eval.py`, e.g. `--task_ids 7,1,6,2,0`.

Check job status with `squeue -u $USER`.

### 4. Run the latency benchmark

From the project root, using an unpruned Pro checkpoint with a 24-block action head:

```bash
sbatch runLatency.sh --checkpoint <path-to-baseline-checkpoint>
```

This benchmarks removing 0, 1, 3, and 12 final decoder layers using the existing uv environment. All configurations use the same baseline checkpoint, with model adaptations applied in memory only. Results and summaries are saved under `src/latency_bench/results/<run-folder>/`.

To view options:

```bash
bash runLatency.sh --help
```

### 5. Summarize the results

```bash
uv run --no-sync python src/latency_bench/summarize_end_removal.py \
  --results_dir src/latency_bench/results/<run-folder>
```
This writes `end_removal_summary.md` and `.csv` with per-k latency, and `e2e_speedup_vs_k0` — the actual number this project is trying to produce.

### 6. Make the plots

```bash
uv run --no-sync python plot_results.py
```
Reads `data/` and saves the plots to `figures/`.

## Demo  
- This is a research project, so there is no application or front end to demo. Our results are presented in the video linked at the top of this README.
---
