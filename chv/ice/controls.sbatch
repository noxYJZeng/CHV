#!/usr/bin/env bash
#SBATCH -J chv-controls
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
# Diagnostic (not preregistered): positive/negative control skills plus the ablation writers on the dev bank.
# SCOPE=span scores the query/answer span (as the gate did); SCOPE=all scores every response token.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
SCOPE=${SCOPE:?set SCOPE to span or all}; B="$DATA/chv/banks"; E="$DATA/chv/eval/dev"; C="$E/controls_$SCOPE"; mkdir -p "$C"
"$PY_CHV" -m chv.scripts.control_skills --bank "$B/dev.jsonl" --returns "$RETURNS" --out_dir "$C"
skills=("$C"/ctrl_*.jsonl "$E/sft.jsonl")
for s in 17 29 43; do for m in chv likelihood; do skills+=("$E/${m}_s${s}.jsonl"); done; done
for m in same_question trajectory; do
  "$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --model "$PI0" \
      --lora "$DATA/chv/runs/writer_${m}_s17/update_50" --name "${m}_s17" --out "$C/${m}_s17.jsonl"
  skills+=("$C/${m}_s17.jsonl")
done
flag=(); [ "$SCOPE" = all ] && flag=(--all_tokens)
"$PY_CHV" -m chv.scripts.score_skills --bank "$B/dev.jsonl" --skills "${skills[@]}" --scorer "$PI0" "${flag[@]}" --out "$C/deltas.jsonl"
"$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/dev.jsonl" --deltas "$C/deltas.jsonl" --chv ctrl_best --baseline ctrl_shuffled \
    --extra ctrl_answer ctrl_worst sft chv_s17 chv_s29 chv_s43 likelihood_s17 likelihood_s29 likelihood_s43 \
    same_question_s17 trajectory_s17 --returns "$RETURNS" --out "$C/report_$RETURNS.json"
