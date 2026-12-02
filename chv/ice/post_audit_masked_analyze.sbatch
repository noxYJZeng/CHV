#!/usr/bin/env bash
#SBATCH -J chv-masked-an
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o slurm-%x-%j.out
# Analysis part of chv/ice/post_audit_masked.sbatch on its existing skills and deltas (job 6670302 finished writing and
# scoring, then failed in skill_stats: older dev skill files have no source_qid). Same analyses, unchanged.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; E="$DATA/chv/eval/dev"; O="$DATA/chv/eval/post_audit_masked"
[ "$(wc -l < "$O/deltas.jsonl")" -eq $((18 * 128)) ] || { echo "deltas incomplete"; exit 1; }
git rev-parse HEAD > "$O/commit_analysis.txt" 2>/dev/null || true
writers=(sft chv_s17 chv_s29 chv_s43 likelihood_s17 likelihood_s29 likelihood_s43 same_question_s17 trajectory_s17)
masked=(); unmasked=()
for w in "${writers[@]}"; do
  masked+=("$O/${w}_masked.jsonl")
  case $w in same_question_s17|trajectory_s17) unmasked+=("$E/controls_span/$w.jsonl") ;; *) unmasked+=("$E/$w.jsonl") ;; esac
done
"$PY_CHV" -m chv.scripts.skill_stats --sources "$B/dev_sources.jsonl" --skills "${unmasked[@]}" "${masked[@]}" \
    --out "$O/skill_stats.json"
A=(--bank "$B/dev.jsonl" --deltas "$O/deltas.jsonl" --returns "$RETURNS")
"$PY_CHV" -m chv.scripts.analyze_ha "${A[@]}" --chv chv_s17_masked chv_s29_masked chv_s43_masked --baseline sft_masked \
    --extra likelihood_s17_masked likelihood_s29_masked likelihood_s43_masked same_question_s17_masked trajectory_s17_masked \
    --out "$O/report_masked_chv_vs_sft.json"
"$PY_CHV" -m chv.scripts.analyze_ha "${A[@]}" --chv chv_s17 chv_s29 chv_s43 --baseline sft \
    --extra likelihood_s17 likelihood_s29 likelihood_s43 same_question_s17 trajectory_s17 --out "$O/report_unmasked_chv_vs_sft.json"
for w in "${writers[@]}"; do
  "$PY_CHV" -m chv.scripts.analyze_ha "${A[@]}" --chv "${w}_masked" --baseline "$w" --out "$O/report_${w}_masked_vs_unmasked.json"
done
echo "done"
