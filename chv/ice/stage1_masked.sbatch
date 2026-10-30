#!/usr/bin/env bash
#SBATCH -J chv-stage1-masked
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Stage-1 answer-masked source diagnostic on the dev bank (chv/STAGE1_COMPLETION.md; analyses fixed there before
# this job ran). All nine trained writers and the SFT writer write one greedy skill per answer-masked dev source;
# masked and the existing unmasked dev skills are scored together by the frozen pi_0 (span scope).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; E="$DATA/chv/eval/dev"; O="$DATA/chv/eval/stage1_masked"
[ -e "$O" ] && { echo "REFUSED: $O exists (one run only)"; exit 1; }
mkdir -p "$O"
git rev-parse HEAD > "$O/commit.txt" 2>/dev/null || true
sha256sum "$B/dev.jsonl" "$B/dev_sources.jsonl" "$E"/sft.jsonl "$E"/chv_s*.jsonl "$E"/likelihood_s*.jsonl \
    "$E"/controls_span/same_question_s17.jsonl "$E"/controls_span/trajectory_s17.jsonl > "$O/inputs.sha256"
declare -A LORA=([sft]="")
for s in 17 29 43; do for m in chv likelihood; do LORA[${m}_s$s]="$DATA/chv/runs/writer_${m}_s$s/update_100"; done; done
for m in same_question trajectory; do LORA[${m}_s17]="$DATA/chv/runs/writer_${m}_s17/update_50"; done
writers=(sft chv_s17 chv_s29 chv_s43 likelihood_s17 likelihood_s29 likelihood_s43 same_question_s17 trajectory_s17)
masked=(); unmasked=()
for w in "${writers[@]}"; do
  lora=(); [ -n "${LORA[$w]}" ] && lora=(--lora "${LORA[$w]}")
  "$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --model "$PI0" "${lora[@]}" \
      --mask_answers --name "${w}_masked" --out "$O/${w}_masked.jsonl"
  masked+=("$O/${w}_masked.jsonl")
  case $w in same_question_s17|trajectory_s17) unmasked+=("$E/controls_span/$w.jsonl") ;; *) unmasked+=("$E/$w.jsonl") ;; esac
done
"$PY_CHV" -m chv.scripts.score_skills --bank "$B/dev.jsonl" --skills "${unmasked[@]}" "${masked[@]}" --scorer "$PI0" \
    --out "$O/deltas.jsonl"
"$PY_CHV" -m chv.scripts.skill_stats --sources "$B/dev_sources.jsonl" --skills "${unmasked[@]}" "${masked[@]}" \
    --out "$O/skill_stats.json"
A=(--bank "$B/dev.jsonl" --deltas "$O/deltas.jsonl" --returns "$RETURNS")
# (1) masked CHV - masked SFT (the primary contrast with answer-masked sources)
"$PY_CHV" -m chv.scripts.analyze_ha "${A[@]}" --chv chv_s17_masked chv_s29_masked chv_s43_masked --baseline sft_masked \
    --extra likelihood_s17_masked likelihood_s29_masked likelihood_s43_masked same_question_s17_masked trajectory_s17_masked \
    --out "$O/report_masked_chv_vs_sft.json"
# (2) the same contrast unmasked, rescored in this job (reference; must equal eval/dev/report_f1.json)
"$PY_CHV" -m chv.scripts.analyze_ha "${A[@]}" --chv chv_s17 chv_s29 chv_s43 --baseline sft \
    --extra likelihood_s17 likelihood_s29 likelihood_s43 same_question_s17 trajectory_s17 --out "$O/report_unmasked_chv_vs_sft.json"
# (3) masked - unmasked per writer
for w in "${writers[@]}"; do
  "$PY_CHV" -m chv.scripts.analyze_ha "${A[@]}" --chv "${w}_masked" --baseline "$w" --out "$O/report_${w}_masked_vs_unmasked.json"
done
echo "done"
