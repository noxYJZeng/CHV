#!/usr/bin/env bash
#SBATCH -J chv-smoke-h100
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
# Can an Actor run fit on one 80 GB H100 (retriever + vLLM + trainer)? Loads the retriever, runs 2 real-size grpo
# updates into a throwaway directory and records peak GPU memory. Nothing from it is analysed.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 2000 > "$DATA/logs/smoke_h100_mem_$SLURM_JOB_ID.txt" &
OUT="$DATA/chv/runs/smoke_h100_grpo"; rm -rf "$OUT"
"$PY_CHV" -m chv.scripts.train_stage2 --condition grpo --seed 17 --updates 2 --model "$PI0" --splits "$DATA/chv/splits_v2.json" \
    --questions "$DATA/chv/questions.jsonl" --search_url "$SEARCH_URL" --out "$OUT"
echo "peak GPU memory (MiB): $(sort -n "$DATA/logs/smoke_h100_mem_$SLURM_JOB_ID.txt" | tail -1)"
echo SMOKE_OK
