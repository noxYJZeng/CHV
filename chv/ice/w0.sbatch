#!/usr/bin/env bash
#SBATCH -J chv-w0
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 10:00:00
#SBATCH -o slurm-%x-%j.out
# W0 of chv/WRITER_PLAN.md: L1 states, branch bank and guidance executions with the frozen Group-1 grpo s17
# executor on v2_reserve, then the frozen W0 analysis. No writer, no training. Each step resumes from its file.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; E="$C/eval/w0"
start_retriever 0
for step in states bank execute; do
  CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.w0 $step --splits "$C/splits_v2.json" --questions "$C/questions.jsonl" \
      --model "$PI0" --runs "$C/runs" --search_url "$SEARCH_URL" --out "$E"
done
"$PY_CHV" -m chv.scripts.w0 analyze --out "$E"
