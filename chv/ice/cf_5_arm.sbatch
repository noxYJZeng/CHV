#!/usr/bin/env bash
#SBATCH -J chv-cf-5
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 5 of chv/CF_PLAN.md: decision-position supervision, seed 17, 30 updates, beta = 1.0, then the 1b
# no-guidance evaluation. ARMS = space-separated subset of: distill_correct distill_fixed label. Resumable.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; E="$C/eval/cf_5"; mkdir -p "$E"; LAB="$C/eval/cf_1b/labels_1b.json"
start_retriever 0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for ARM in ${ARMS:?set ARMS}; do
  case "$ARM" in
    distill_correct) X=(--condition cf_distill --cf_guidance correct) ;;
    distill_fixed)   X=(--condition cf_distill --cf_guidance fixed) ;;
    label)           X=(--condition cf_label --cf_guidance correct) ;;
    *) echo "unknown ARM $ARM"; exit 1 ;;
  esac
  OUT="$C/runs/cf5_${ARM}_s17"
  [ -f "$OUT/DONE" ] || CHV_VLLM_GPU_UTIL=0.3 "$PY_CHV" -m chv.scripts.train_stage2 "${X[@]}" --cf_beta 1.0 \
      --cf_labels "$LAB" --cf_diag 1 --seed 17 --updates 30 --model "$PI0" --splits "$C/splits_cf_1b.json" \
      --pool cf_1b_train --questions "$C/questions.jsonl" --search_url "$SEARCH_URL" --out "$OUT"
  [ -f "$E/${ARM}_s17.json" ] || CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.cf_1b evaluate \
      --splits "$C/splits_cf_1b.json" --questions "$C/questions.jsonl" --model "$PI0" --lora "$OUT/final/actor" \
      --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --search_url "$SEARCH_URL" --out "$E/${ARM}_s17.json"
done
