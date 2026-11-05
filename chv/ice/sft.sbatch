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
# The trainer writes a full fp32 HF checkpoint after every epoch; only the last one becomes pi_0 (hard-linked by
# the export). Earlier epochs are deleted once a later one is complete, so the disk peak is two checkpoints instead
# of three (8B: about 66 instead of 100 GB). Training and pi_0 are unchanged.
OUT_DIR="$DATA/models/outputs/sft/chv_sft_${SLURM_JOB_ID:-local}"
prune() {
  local ok=() d i
  for d in $(ls -d "$OUT_DIR"/global_step_* 2>/dev/null | sort -V); do
    if [ -f "$d/model.safetensors.index.json" ]; then ok+=("$d"); fi
  done
  for ((i = 0; i < ${#ok[@]} - 1; i++)); do rm -rf "${ok[i]}" && echo "pruned ${ok[i]}"; done
}
( while sleep 60; do prune; done ) & PRUNER=$!
trap 'kill $PRUNER 2>/dev/null || true' EXIT
OUTPUT_DIR="$OUT_DIR" MODEL_PATH="$BASE_MODEL" TRAIN_DATA="$SFT_DIR/sft_episode_skill_train.parquet" VAL_DATA="$SFT_DIR/sft_episode_skill_val.parquet" \
EXPORT_MODEL_DIR="$PI0" NPROC_PER_NODE=${SFT_NPROC:-1} SFT_CONDA_ENV="$ENVS/sdar" TRAINER_LOGGER="['console']" MODELS_ROOT="$DATA/models" \
    bash scripts/sft/search/train_sft.sh +data.apply_chat_template_kwargs.enable_thinking=False
test -f "$PI0/config.json"
kill $PRUNER 2>/dev/null || true; prune
