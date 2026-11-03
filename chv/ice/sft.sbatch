#!/usr/bin/env bash
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH -t 06:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -J chv-sft
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
# SEED's SFT trainer on the warm-start data -> pi_0 at $PI0 (Qwen3 thinking disabled, as at inference).
# SFT_NPROC: GPUs for FSDP (1 for 1.7B/4B; 2 for 8B, submitted with --gres=gpu:h200:2 by chv/ice/submit_scale.sh).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
module load anaconda3/2023.03   # SEED's script activates SFT_CONDA_ENV (an empty value falls back to "copd")
SFT_DIR="$DATA/chv/sft"
MODEL_PATH="$BASE_MODEL" TRAIN_DATA="$SFT_DIR/sft_episode_skill_train.parquet" VAL_DATA="$SFT_DIR/sft_episode_skill_val.parquet" \
EXPORT_MODEL_DIR="$PI0" NPROC_PER_NODE=${SFT_NPROC:-1} SFT_CONDA_ENV="$ENVS/sdar" TRAINER_LOGGER="['console']" MODELS_ROOT="$DATA/models" \
    bash scripts/sft/search/train_sft.sh +data.apply_chat_template_kwargs.enable_thinking=False
test -f "$PI0/config.json"
