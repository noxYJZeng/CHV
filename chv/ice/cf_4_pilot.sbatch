#!/usr/bin/env bash
#SBATCH -J chv-cf-4b-pilot
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 4, step 4b of chv/CF_PLAN.md: bounded signed term (lambda = 0.1 fixed), arms cond and fixed,
# seed 17, 5 updates on cf_1b_train with diagnostics, then the frozen stability rule. No evaluation.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; LAB="$C/eval/cf_1b/labels_1b.json"
start_retriever 0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for ARM in cond fixed; do
  G=$([ "$ARM" = cond ] && echo correct || echo fixed)
  OUT="$C/runs/cf4_pilot_${ARM}_s17"
  [ -f "$OUT/DONE" ] || CHV_VLLM_GPU_UTIL=0.3 "$PY_CHV" -m chv.scripts.train_stage2 --condition cf_signed --cf_guidance "$G" \
      --cf_lambda 0.1 --cf_labels "$LAB" --cf_diag 1 --seed 17 --updates 5 --ckpt_every 5 --model "$PI0" \
      --splits "$C/splits_cf_1b.json" --pool cf_1b_train --questions "$C/questions.jsonl" --search_url "$SEARCH_URL" \
      --out "$OUT"
done
"$PY_CHV" -m chv.scripts.cf_4 pilot --runs "$C/runs" --out "$C/eval/cf_4"
