#!/usr/bin/env bash
#SBATCH -J chv-eval-full
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out
# SEED-protocol full test evaluation (chv/scripts/eval_full.py): all 51,713 Search-R1 test records, temperature 0.4,
# for pi_0 and the W0/X1 executor E0 (Group-1 stage2_grpo_s17 final). A 3-per-set smoke run goes first.
# One H100 also works (chunked retriever ~33 GB): submit with --gres=gpu:h100:1; both copies may be queued at once.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
race_twins
start_retriever 0
export CHV_VLLM_GPU_UTIL=${EVAL_UTIL:-0.40}
EV="$DATA/chv/eval/full"; T="$DATA/searchR1/test.parquet"
E0="$DATA/chv/runs/stage2_grpo_s17/final/actor"
"$PY_CHV" -m chv.scripts.eval_full --test_parquet "$T" --model "$PI0" --search_url "$SEARCH_URL" \
    --out "$EV/smoke_e0" --lora "$E0" --limit 3
for m in pi0 e0; do
  lora=(); [ "$m" = e0 ] && lora=(--lora "$E0")
  t0=$(date +%s)
  "$PY_CHV" -m chv.scripts.eval_full --test_parquet "$T" --model "$PI0" "${lora[@]}" --search_url "$SEARCH_URL" \
      --out "$EV/$m"
  echo "{\"phase\": \"eval_full_$m\", \"wall_s\": $(( $(date +%s) - t0 )), \"job\": \"$SLURM_JOB_ID\"}" >> "$EV/cost.jsonl"
done
