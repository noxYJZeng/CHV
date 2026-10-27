#!/usr/bin/env bash
#SBATCH -J chv-grpo-final
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%x-%j.out
# After a chv/ice/grpo_seed.sbatch run reached TOTAL_STEPS: merge the final FSDP checkpoint into a Hugging Face
# model (bf16) and evaluate it on all 51,713 test records at temperature 0.4 (chv/scripts/eval_full.py).
#   RUN=<name> [TOTAL_STEPS=150] sbatch chv/ice/grpo_final.sbatch
# The FSDP checkpoint is kept (resume / archive decisions are made after the evaluation).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
race_twins
need_space 8   # merged HF model (~3.4 GiB) + its .tmp copy
: "${RUN:?set RUN}"
TOTAL_STEPS=${TOTAL_STEPS:-150}
RD="$DATA/chv/runs/grpo_seed/$RUN"; CK="$RD/checkpoints"; HF="$RD/hf_step$TOTAL_STEPS"
OUT="$DATA/chv/eval/full/grpo_seed_${RUN//\//_}"
lock_or_exit "$HF.d"; lock_or_exit "$OUT"   # one copy merges and evaluates
last=$(cat "$CK/latest_checkpointed_iteration.txt" 2>/dev/null || echo none)
[ "$last" = "$TOTAL_STEPS" ] || { echo "STOPPED: $RUN is at step $last, not $TOTAL_STEPS"; exit 1; }
if [ ! -s "$HF/config.json" ]; then
  rm -rf "$HF.tmp"
  "$PY_CHV" scripts/model_merger.py merge --backend fsdp --local_dir "$CK/global_step_$TOTAL_STEPS/actor" \
      --target_dir "$HF.tmp"
  ls "$HF.tmp"/*.safetensors > /dev/null && mv "$HF.tmp" "$HF"
  (cd "$HF" && sha256sum * > "../hf_step$TOTAL_STEPS.sha256")
fi
INIT_DIR=$(sed -n 's/^actor_rollout_ref.model.path=//p' "$RD/config.txt")
"$PY_CHV" -m chv.scripts.check_merged --merged "$HF" --base "$INIT_DIR" --out "$RD/merge_check.json"
start_retriever 0
export CHV_VLLM_GPU_UTIL=${EVAL_UTIL:-0.40}
t0=$(date +%s)
"$PY_CHV" -m chv.scripts.eval_full --test_parquet "$DATA/searchR1/test.parquet" --model "$HF" \
    --search_url "$SEARCH_URL" --out "$OUT"
echo "{\"phase\": \"eval_full_grpo_seed_$RUN\", \"wall_s\": $(( $(date +%s) - t0 )), \"job\": \"$SLURM_JOB_ID\"}" >> "$DATA/chv/eval/full/cost.jsonl"
