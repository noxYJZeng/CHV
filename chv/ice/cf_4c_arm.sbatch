#!/usr/bin/env bash
#SBATCH -J chv-cf-4c
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 4, step 4c of chv/CF_PLAN.md: ARM=cond|fixed, lambda = 0.1, seeds 17 / 29 / 43 in turn, 30 updates
# each on cf_1b_train with diagnostics (S1-S6), then the 1b no-guidance evaluation (records adapter path, ids,
# sha256). Resumes from <run>/ckpt; finished runs and evals are skipped. SMOKE=1 first checks the decision-token
# probability measurement on 5 states with pi_0.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; E="$C/eval/cf_4c"; ARM=${ARM:?set ARM}; mkdir -p "$E"
LAB="$C/eval/cf_1b/labels_1b.json"
case "$ARM" in
  cond)  G=correct ;;
  fixed) G=fixed ;;
  *) echo "unknown ARM $ARM"; exit 1 ;;
esac
start_retriever 0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "${SMOKE:-0}" = 1 ] && [ ! -f "$E/smoke/probs_pi0.json" ]; then
  CHV_VLLM_GPU_UTIL=0.3 "$PY_CHV" -m chv.scripts.cf_4 probs --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --model "$PI0" \
      --runs "$C/runs" --only pi0 --limit 5 --out "$E/smoke" || echo "SMOKE FAILED (training continues)"
fi
for SEED in 17 29 43; do
  OUT="$C/runs/cf4c_${ARM}_s${SEED}"
  if [ ! -f "$OUT/DONE" ]; then
    CHV_VLLM_GPU_UTIL=0.3 "$PY_CHV" -m chv.scripts.train_stage2 --condition cf_signed --cf_guidance "$G" --cf_lambda 0.1 \
        --cf_labels "$LAB" --cf_diag 1 --seed "$SEED" --updates 30 --model "$PI0" \
        --splits "$C/splits_cf_1b.json" --pool cf_1b_train --questions "$C/questions.jsonl" --search_url "$SEARCH_URL" \
        --out "$OUT"
  fi
  if [ ! -f "$E/${ARM}_s${SEED}.json" ]; then
    CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.cf_1b evaluate --splits "$C/splits_cf_1b.json" \
        --questions "$C/questions.jsonl" --model "$PI0" --lora "$OUT/final/actor" \
        --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --search_url "$SEARCH_URL" --out "$E/${ARM}_s${SEED}.json"
  fi
done
