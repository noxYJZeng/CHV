#!/usr/bin/env bash
#SBATCH -J chv-warmstart
#SBATCH -t 12:00:00
#SBATCH --mem=64G
#SBATCH -c 8
# Usage: STAGE=data|sft sbatch $SLURM_PARTITION $SLURM_GPU chv/ice/warmstart.sbatch
#   data : base-model episodes on held-out train questions, annotated with our writer prompt
#          (needs OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL in the environment)
#   sft  : SEED's SFT trainer on that data -> pi_0 at $PI0
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/chv/ice/config.sh"   # submit from the repo root
cd "$CHV_ROOT"
BASE=${BASE_MODEL:-Qwen/Qwen3-1.7B}
SFT_DIR="$DATA/chv/sft"
case "${STAGE:?set STAGE}" in
  data)
    conda run --no-capture-output -n "$CONDA_SEED" python -m chv.scripts.build_sft_data \
        --splits "$DATA/chv/splits.json" --questions "$DATA/chv/questions.jsonl" --base_model "$BASE" \
        --search_url "$SEARCH_URL" --n_questions 128 --rollouts 8 --out_dir "$SFT_DIR" ;;
  sft)
    MODEL_PATH="$BASE" TRAIN_DATA="$SFT_DIR/sft_episode_skill_train.parquet" VAL_DATA="$SFT_DIR/sft_episode_skill_val.parquet" \
    EXPORT_MODEL_DIR="$PI0" NPROC_PER_NODE=${NPROC_PER_NODE:-1} SFT_CONDA_ENV="$CONDA_SEED" TRAINER_LOGGER="['console']" \
    MODELS_ROOT="$DATA/models" bash scripts/sft/search/train_sft.sh ;;
esac
