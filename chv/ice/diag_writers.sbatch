#!/usr/bin/env bash
#SBATCH -J chv-diag-writers
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
# Diagnostic (dev only): input-matched strong writer and same-question experience.
#   cross-question (dev_sources):   sft, chv_s17 (existing), strong (ANNOTATOR_MODEL, same prompt and limit)
#   same-question (fresh pi_0 episode on the target's own question): sft_sameq, chv_s17_sameq, strong_sameq
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.45
B="$DATA/chv/banks"; E="$DATA/chv/eval/dev"; D="$E/diag"; mkdir -p "$D"
CHV="$DATA/chv/runs/writer_chv_s17/update_100"
"$PY_CHV" -m chv.scripts.sample_target_episodes --bank "$B/dev.jsonl" --model "$PI0" --search_url "$SEARCH_URL" \
    --out "$D/dev_sameq_sources.jsonl"
W() { "$PY_CHV" -m chv.scripts.write_skills "$@"; }
W --sources "$B/dev_sources.jsonl" --model "$ANNOTATOR_MODEL" --name strong --out "$D/strong.jsonl"
W --sources "$D/dev_sameq_sources.jsonl" --model "$PI0" --name sft_sameq --out "$D/sft_sameq.jsonl"
W --sources "$D/dev_sameq_sources.jsonl" --model "$PI0" --lora "$CHV" --name chv_s17_sameq --out "$D/chv_s17_sameq.jsonl"
W --sources "$D/dev_sameq_sources.jsonl" --model "$ANNOTATOR_MODEL" --name strong_sameq --out "$D/strong_sameq.jsonl"
skills=("$E/sft.jsonl" "$E/chv_s17.jsonl" "$D/strong.jsonl" "$D/sft_sameq.jsonl" "$D/chv_s17_sameq.jsonl" "$D/strong_sameq.jsonl")
for scope in span all; do
  flag=(); [ "$scope" = all ] && flag=(--all_tokens)
  "$PY_CHV" -m chv.scripts.score_skills --bank "$B/dev.jsonl" --skills "${skills[@]}" --scorer "$PI0" "${flag[@]}" \
      --out "$D/deltas_$scope.jsonl"
  "$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/dev.jsonl" --deltas "$D/deltas_$scope.jsonl" --chv strong \
      --baseline sft --extra chv_s17 sft_sameq chv_s17_sameq strong_sameq --returns "$RETURNS" --out "$D/report_${RETURNS}_$scope.json"
done
