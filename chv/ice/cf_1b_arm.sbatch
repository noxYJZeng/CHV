#!/usr/bin/env bash
#SBATCH -J chv-cf-1b
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out
# Step 1b of chv/CF_PLAN.md: ARM=grpo|fixed|cond|gated, seeds 17 / 29 / 43 in turn, 30 updates each on
# cf_1b_train, then the no-guidance evaluation. Resumes from <run>/ckpt; finished runs and evals are skipped.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; E="$C/eval/cf_1b"; ARM=${ARM:?set ARM}
LAM=$("$PY_CHV" -c "import json; print(json.load(open('$E/lambda.json'))['lambda'])")
LAB="$E/labels_1b.json"
case "$ARM" in
  grpo)  EXTRA=(--condition grpo) ;;
  fixed) EXTRA=(--condition cf_signed --cf_guidance fixed --cf_lambda "$LAM" --cf_labels "$LAB") ;;
  cond)  EXTRA=(--condition cf_signed --cf_guidance correct --cf_lambda "$LAM" --cf_labels "$LAB") ;;
  gated) EXTRA=(--condition cf_gated --cf_guidance correct --opd_coef 0.01 --cf_labels "$LAB") ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
start_retriever 0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for SEED in 17 29 43; do
  OUT="$C/runs/cf1b_${ARM}_s${SEED}"
  if [ ! -f "$OUT/DONE" ]; then
    CHV_VLLM_GPU_UTIL=0.3 "$PY_CHV" -m chv.scripts.train_stage2 "${EXTRA[@]}" --seed "$SEED" --updates 30 --model "$PI0" \
        --splits "$C/splits_cf_1b.json" --pool cf_1b_train --questions "$C/questions.jsonl" --search_url "$SEARCH_URL" \
        --out "$OUT"
  fi
  if [ ! -f "$E/${ARM}_s${SEED}.json" ]; then
    CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.cf_1b evaluate --splits "$C/splits_cf_1b.json" \
        --questions "$C/questions.jsonl" --model "$PI0" --lora "$OUT/final/actor" \
        --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --search_url "$SEARCH_URL" --out "$E/${ARM}_s${SEED}.json"
  fi
done
