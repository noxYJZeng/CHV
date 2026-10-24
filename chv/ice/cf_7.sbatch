#!/usr/bin/env bash
#SBATCH -J chv-cf-7-route
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 7 of chv/CF_PLAN.md: new pools, frozen grpo_s17 type-forced values, executor features, router fit,
# frozen router, dev check, the one confirmation analysis. No Actor training. Each step resumes from its files.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; E="$C/eval/cf_7"; mkdir -p "$E"
"$PY_CHV" -m chv.scripts.cf_7 splits --splits "$C/splits_cf_1b.json" --splits_v2 "$C/splits_v2.json" \
    --questions "$C/questions.jsonl" --out "$C/splits_cf_7.json"
start_retriever 0
CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.cf_7 measure --splits "$C/splits_cf_7.json" --questions "$C/questions.jsonl" \
    --model "$PI0" --runs "$C/runs" --search_url "$SEARCH_URL" --out "$E"
"$PY_CHV" -m chv.scripts.cf_7 features --splits "$C/splits_cf_7.json" --questions "$C/questions.jsonl" --model "$PI0" \
    --runs "$C/runs" --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --a6_states "$C/eval/cf_6/states.json" --out "$E"
"$PY_CHV" -m chv.scripts.cf_7 fit --out "$E" --a6_states "$C/eval/cf_6/states.json" --a6_exec "$C/eval/cf_6/exec_grpo.jsonl"
