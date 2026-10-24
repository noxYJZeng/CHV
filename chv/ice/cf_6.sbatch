#!/usr/bin/env bash
#SBATCH -J chv-cf-6-diag
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 6 of chv/CF_PLAN.md: type-forced values of grpo_s17, distill_correct_s17 and distill_fixed_s17 on
# the fixed held-out state sample, then the frozen routing vs execution reading. No training.
# Each executor's file is skipped when it exists (a resubmitted job resumes).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"
start_retriever 0
CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.cf_6 measure --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" \
    --model "$PI0" --runs "$C/runs" --search_url "$SEARCH_URL" --out "$C/eval/cf_6"
"$PY_CHV" -m chv.scripts.cf_6 analyze --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --eval "$C/eval" --out "$C/eval/cf_6"
