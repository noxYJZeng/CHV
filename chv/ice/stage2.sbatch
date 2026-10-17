#!/usr/bin/env bash
#SBATCH -J chv-stage2
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -t 16:00:00
#SBATCH -o slurm-%x-%j.out
# COND=seed_sync|frozen_sft|frozen_chv|branch_adv|grpo SEED=17 ENV_STEP_CAP=<from pilot>
# Long runs: bash chv/ice/chain.sh 3 chv/ice/stage2.sbatch  (resumes from <out>/ckpt; evaluates once DONE)
# Second round (chv/ACTOR_PLAN.md): Actor training questions = splits_v2 "train" pool; learning curve =
# update_25/50/75 on the first CURVE_LIMIT questions of each test panel; final = all panel questions.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COND=${COND:?set COND}; SEED=${SEED:-17}; CAP=${ENV_STEP_CAP:-0}
OUT="$DATA/chv/runs/stage2_${COND}_s${SEED}"
if [ ! -f "$OUT/DONE" ]; then
  "$PY_CHV" -m chv.scripts.train_stage2 --condition "$COND" --seed "$SEED" --model "$PI0" \
      --writer_lora "${WRITER_LORA:-$DATA/chv/runs/writer_chv_s${SEED}/update_100}" --splits "$DATA/chv/splits_v2.json" \
      --questions "$DATA/chv/questions.jsonl" --search_url "$SEARCH_URL" --env_step_cap "$CAP" --out "$OUT"
fi
EV="$DATA/chv/eval/stage2"; mkdir -p "$EV"
if [ -f "$OUT/DONE" ] && [ ! -f "$EV/${COND}_s${SEED}.json" ]; then
  "$PY_CHV" -m chv.scripts.eval_policy --panels "$DATA/chv/test_panels.json" --model "$PI0" --lora "$OUT/final/actor" \
      --search_url "$SEARCH_URL" --out "$EV/${COND}_s${SEED}.json"
fi
for U in 25 50 75; do
  if [ -f "$OUT/DONE" ] && [ -d "$OUT/update_$U" ] && [ ! -f "$EV/${COND}_s${SEED}_u$U.json" ]; then
    "$PY_CHV" -m chv.scripts.eval_policy --panels "$DATA/chv/test_panels.json" --model "$PI0" \
        --lora "$OUT/update_$U/actor" --limit_per_source "${CURVE_LIMIT:-200}" --search_url "$SEARCH_URL" \
        --out "$EV/${COND}_s${SEED}_u$U.json"
  fi
done
