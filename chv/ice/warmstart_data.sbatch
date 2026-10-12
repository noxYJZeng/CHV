#!/usr/bin/env bash
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -J chv-wsdata
#SBATCH --gres=gpu:h200:2
#SBATCH --mem=200G
# Warm-start SFT data: base-model episodes (GPU 0, with the retriever) annotated by a local $ANNOTATOR_MODEL (GPU 1)
# using the CHV writer prompt.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
start_retriever 0
start_annotator "$ANNOTATOR_MODEL" 1
CUDA_VISIBLE_DEVICES=0 CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.build_sft_data --splits "$DATA/chv/splits.json" \
    --questions "$DATA/chv/questions.jsonl" --base_model "$BASE_MODEL" --search_url "$SEARCH_URL" \
    --n_questions 128 --rollouts 8 --workers 32 --out_dir "$DATA/chv/sft"
