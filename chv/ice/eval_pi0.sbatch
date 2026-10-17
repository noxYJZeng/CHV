#!/usr/bin/env bash
#SBATCH -J chv-eval-pi0
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o slurm-%x-%j.out
# Reference for the Actor experiment (chv/ACTOR_PLAN.md): greedy pi_0 without training, full test panels and the
# 200-per-panel learning-curve subset (= update 0).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.3
EV="$DATA/chv/eval/stage2"; mkdir -p "$EV"
"$PY_CHV" -m chv.scripts.eval_policy --panels "$DATA/chv/test_panels.json" --model "$PI0" --search_url "$SEARCH_URL" \
    --out "$EV/pi0.json"
