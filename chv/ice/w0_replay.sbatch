#!/usr/bin/env bash
#SBATCH -J chv-w0-replay
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -o slurm-%x-%j.out
# W0 next-action replay (chv/scripts/w0_replay.py): D-text next action only, same engine settings as W0
# (CHV_VLLM_GPU_UTIL 0.45), no retriever, no continuation, no returns.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; E="$C/eval/w0"
CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.w0_replay generate --model "$PI0" --runs "$C/runs" --out "$E"
"$PY_CHV" -m chv.scripts.w0_replay analyze --out "$E"
