#!/usr/bin/env bash
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -J chv-writer
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
# MODE=chv|likelihood (seeds 17/29/43) or same_question|trajectory (UPDATES=50). Resumes from <out>/ckpt.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
export CHV_VLLM_GPU_UTIL=0.35   # vLLM samples skills; the HF writer and frozen scorer share the GPU
MODE=${MODE:-chv}; SEED=${SEED:-17}; UPDATES=${UPDATES:-100}
"$PY_CHV" -m chv.scripts.train_writer --model "$PI0" --bank "$DATA/chv/banks/train.jsonl" \
    --episodes "$DATA/chv/banks/train_episodes.jsonl" --reward_mode "$MODE" --returns "$RETURNS" --seed "$SEED" --updates "$UPDATES" \
    --out "$DATA/chv/runs/writer_${MODE}_s${SEED}"
