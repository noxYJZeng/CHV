#!/usr/bin/env bash
#SBATCH -J chv-warmstart
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o slurm-%x-%j.out
# STAGE=data : base-model episodes annotated with the CHV writer prompt (needs OPENAI_BASE_URL/API_KEY/MODEL)
# STAGE=sft  : SEED's SFT trainer on that data -> pi_0 at $PI0
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"
cd "$CHV_ROOT"
SFT_DIR="$DATA/chv/sft"
case "${STAGE:?set STAGE}" in
  data) "$PY_CHV" -m chv.scripts.build_sft_data --splits "$DATA/chv/splits.json" --questions "$DATA/chv/questions.jsonl" \
            --base_model "$BASE_MODEL" --search_url "$SEARCH_URL" --n_questions 128 --rollouts 8 --out_dir "$SFT_DIR" ;;
  sft)  module load anaconda3/2023.03   # SEED's SFT script activates SFT_CONDA_ENV (an empty value falls back to "copd")
        MODEL_PATH="$BASE_MODEL" TRAIN_DATA="$SFT_DIR/sft_episode_skill_train.parquet" \
        VAL_DATA="$SFT_DIR/sft_episode_skill_val.parquet" EXPORT_MODEL_DIR="$PI0" NPROC_PER_NODE=1 SFT_CONDA_ENV="$ENVS/chv" \
        TRAINER_LOGGER="['console']" MODELS_ROOT="$DATA/models" bash scripts/sft/search/train_sft.sh ;;
esac
