#!/usr/bin/env bash
#SBATCH -J chv-cf-5-final
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 5: decision-token probabilities of the three new Actors, then the frozen fit check and held-out report.
# References (same seed 17, data, settings, evaluation) are linked in: 1b grpo_s17, 4c cond_s17 / fixed_s17, pi_0.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
C="$DATA/chv"; E="$C/eval/cf_5"; R="$C/runs"; mkdir -p "$E"
ln -sf "$C/eval/cf_1b/grpo_s17.json" "$E/grpo_s17.json"; ln -sf "$C/eval/cf_1b/pi0.json" "$E/pi0.json"
ln -sf "$C/eval/cf_4c/cond_s17.json" "$E/cond4c_s17.json"; ln -sf "$C/eval/cf_4c/fixed_s17.json" "$E/fixed4c_s17.json"
ln -sf "$C/eval/cf_4c/probs_grpo_s17.json" "$E/probs_grpo_s17.json"; ln -sf "$C/eval/cf_4c/probs_pi0.json" "$E/probs_pi0.json"
ln -sf "$C/eval/cf_4c/probs_cond_s17.json" "$E/probs_cond4c_s17.json"
ln -sf "$C/eval/cf_4c/probs_fixed_s17.json" "$E/probs_fixed4c_s17.json"
AD="{\"distill_correct_s17\": \"$R/cf5_distill_correct_s17/final/actor\", \"distill_fixed_s17\": \"$R/cf5_distill_fixed_s17/final/actor\", \"label_s17\": \"$R/cf5_label_s17/final/actor\"}"
CHV_VLLM_GPU_UTIL=0.6 "$PY_CHV" -m chv.scripts.cf_4 probs --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --model "$PI0" \
    --adapters "$AD" --out "$E"
"$PY_CHV" -m chv.scripts.cf_4 analyze5 --runs "$R" --out "$E"
