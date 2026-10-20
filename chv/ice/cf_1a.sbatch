#!/usr/bin/env bash
#SBATCH -J chv-cf-1a
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Step 1a of chv/CF_PLAN.md. Creates splits_cf.json and confirm_panels.json once (confirmation panels are
# not read here), then type values, cross-fitted selection and guidance executions for pi_0 and grpo_s29.
# Phase files make a resubmitted job resume. Smoke test: N_PER_SOURCE=5 (writes eval/cf_1a_smoke, discarded).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"
if [ ! -f "$C/splits_cf.json" ]; then
  "$PY_CHV" -m chv.splits_cf --splits "$C/splits_v2.json" --questions "$C/questions.jsonl" --out "$C/splits_cf.json" \
      --test_parquet "$DATA/searchR1/test.parquet" --old_panels "$C/test_panels.json" --confirm_out "$C/confirm_panels.json"
  sha256sum "$C/splits_cf.json" "$C/confirm_panels.json"
fi
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.45
N=${N_PER_SOURCE:-150}; OUT="$C/eval/cf_1a"; [ "$N" = 150 ] || OUT="$C/eval/cf_1a_smoke"
"$PY_CHV" -m chv.scripts.cf_1a --splits "$C/splits_cf.json" --questions "$C/questions.jsonl" --model "$PI0" \
    --policy pi0 --policy "grpo_s29=$C/runs/stage2_grpo_s29/final/actor" --search_url "$SEARCH_URL" \
    --n_per_source "$N" --out_dir "$OUT"
