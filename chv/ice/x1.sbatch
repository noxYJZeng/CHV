#!/usr/bin/env bash
#SBATCH -J chv-x1
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out
# X1 of chv/WRITER_PLAN.md (frozen 2026-10-25): exploratory single-seed writer trial on development data.
# One H200: job-local retriever, then each step in its own process (each resumes from its files).
# X1_SMOKE=1 runs the engineering check (tiny sizes) into eval/x1_smoke.
# On one H100 (retriever ~33 GB via the chunked loader) submit with --gres=gpu:h100:1 and lower memory fractions:
# X1_UTIL=0.40 X1_GRPO_UTIL=0.30 X1_ANN_UTIL=0.40 (memory split only; the design is unchanged).
# On two H100s submit with --gres=gpu:h100:2 -t 8:00:00 and X1_RET_GPU=1: the retriever gets GPU 1 alone and every
# other step sees only GPU 0, so the default fractions keep their headroom (16 GPU-h cap / 2 GPUs = 8 h).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
race_twins  # an H200 copy and a 2x H100 copy may both be queued
C="$DATA/chv"; W0="$C/eval/w0"; E="$C/eval/${X1_OUT:-x1}"
A=(--model "$PI0" --runs "$C/runs" --out "$E" --w0 "$W0" --search_url)
start_retriever "${X1_RET_GPU:-0}"
export CUDA_VISIBLE_DEVICES=0
export CHV_VLLM_GPU_UTIL=${X1_UTIL:-0.45}
"$PY_CHV" -m chv.scripts.x1 states --splits "$C/splits_v2.json" --questions "$C/questions.jsonl" "${A[@]}" "$SEARCH_URL"
"$PY_CHV" -m chv.scripts.x1 bank "${A[@]}" "$SEARCH_URL"
"$PY_CHV" -m chv.scripts.x1 inputs "${A[@]}" "$SEARCH_URL"
if [ ! -f "$E/targets.jsonl" ]; then
  t0=$(date +%s); start_annotator "$ANNOTATOR_MODEL" 0 "${X1_ANN_UTIL:-0.45}"
  echo "{\"phase\": \"annotator_start\", \"wall_s\": $(( $(date +%s) - t0 )), \"gpus\": 1, \"gpu_h\": $(python3 -c "print(($(date +%s)-$t0)/3600)"), \"job\": \"$SLURM_JOB_ID\"}" >> "$E/cost.jsonl"
  "$PY_CHV" -m chv.scripts.x1 annotate --model "$PI0" --out "$E"
  stop_annotator
fi
"$PY_CHV" -m chv.scripts.x1 sft "${A[@]}" "$SEARCH_URL"
CHV_VLLM_GPU_UTIL=${X1_GRPO_UTIL:-0.40} "$PY_CHV" -m chv.scripts.x1 grpo "${A[@]}" "$SEARCH_URL"
"$PY_CHV" -m chv.scripts.x1 sftc "${A[@]}" "$SEARCH_URL"
"$PY_CHV" -m chv.scripts.x1 advise "${A[@]}" "$SEARCH_URL"
"$PY_CHV" -m chv.scripts.x1 execute "${A[@]}" "$SEARCH_URL"
"$PY_CHV" -m chv.scripts.x1 analyze --w0 "$W0" --out "$E"
