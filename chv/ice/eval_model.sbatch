#!/usr/bin/env bash
#SBATCH -J chv-eval-model
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%x-%j.out
# Full-test evaluation (chv/scripts/eval_full.py, 51,713 records, temperature 0.4) of one Hugging Face model.
#   NAME=vanilla MODEL=$HOME/scratch/models/Qwen3-1.7B sbatch chv/ice/eval_model.sbatch
# A 3-per-set smoke run goes first (into smoke_$NAME). Both directories are locked against twin copies.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
race_twins
need_space 3
: "${NAME:?set NAME}" "${MODEL:?set MODEL}"
EV="$DATA/chv/eval/full"
lock_or_exit "$EV/$NAME"   # one writer per output directory (twins); eval_full.py refuses a mismatched resume
start_retriever 0
export CHV_VLLM_GPU_UTIL=${EVAL_UTIL:-0.40}
T="$DATA/searchR1/test.parquet"
lock_or_exit "$EV/smoke_$NAME"
"$PY_CHV" -m chv.scripts.eval_full --test_parquet "$T" --model "$MODEL" --search_url "$SEARCH_URL" \
    --out "$EV/smoke_$NAME" --limit 3
t0=$(date +%s)
"$PY_CHV" -m chv.scripts.eval_full --test_parquet "$T" --model "$MODEL" --search_url "$SEARCH_URL" --out "$EV/$NAME"
echo "{\"phase\": \"eval_full_$NAME\", \"wall_s\": $(( $(date +%s) - t0 )), \"job\": \"$SLURM_JOB_ID\"}" >> "$EV/cost.jsonl"
