#!/usr/bin/env bash
#SBATCH -J chv-diag-source
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Diagnostic (dev only): does the 8B writer's gain depend on reading the source episode?
#   strong            existing 8B skills, original source-target pairing
#   strong_shuffled   the same skills deranged within data source
#   noexp_greedy      8B with the task type only (greedy: one skill per data source)
#   noexp_sampled     8B with the task type only, one sampled skill (T=1) per target
#   fixed_generic     one generic skill fixed in advance (chv.scripts.derived_skills.FIXED_GENERIC_SKILL)
# Primary scope: span (preregistered); all-token as supplementary. Paired Delta_HA strong - each control.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; E="$DATA/chv/eval/dev"; D="$E/diag"; S="$D/source"; mkdir -p "$S"
W() { "$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --model "$ANNOTATOR_MODEL" --no_experience "$@"; }
W --name noexp_greedy --out "$S/noexp_greedy.jsonl"
W --name noexp_sampled --temperature 1.0 --seed 1 --out "$S/noexp_sampled.jsonl"
"$PY_CHV" -m chv.scripts.derived_skills --bank "$B/dev.jsonl" --skills "$D/strong.jsonl" --name strong --out_dir "$S"
skills=("$E/sft.jsonl" "$D/strong.jsonl" "$S/strong_shuffled.jsonl" "$S/noexp_greedy.jsonl" "$S/noexp_sampled.jsonl" "$S/fixed_generic.jsonl")
for scope in span all; do
  flag=(); [ "$scope" = all ] && flag=(--all_tokens)
  "$PY_CHV" -m chv.scripts.score_skills --bank "$B/dev.jsonl" --skills "${skills[@]}" --scorer "$PI0" "${flag[@]}" \
      --out "$S/deltas_$scope.jsonl"
  for base in strong_shuffled noexp_greedy noexp_sampled fixed_generic sft; do
    "$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/dev.jsonl" --deltas "$S/deltas_$scope.jsonl" --chv strong \
        --baseline "$base" --returns "$RETURNS" --out "$S/report_${RETURNS}_${scope}_vs_$base.json"
  done
done
