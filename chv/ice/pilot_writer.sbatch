#!/usr/bin/env bash
#SBATCH -J chv-pilot
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 10:00:00
#SBATCH -o slurm-%x-%j.out
# Dev-only writer pilot (diagnostic, Amendment 2 candidate): train a CHV writer with extra TrainConfig
# flags (ARGS), then write dev skills and report HA (span and all-token Delta) against the SFT writer.
# NAME=pilot_a ARGS="--target_reward ha --min_gap 0.25 --lr 1e-4 --kl_coef 0.001" sbatch chv/ice/pilot_writer.sbatch
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
export CHV_VLLM_GPU_UTIL=0.35
NAME=${NAME:?set NAME}; UPDATES=${UPDATES:-50}; SEED=${SEED:-17}
B="$DATA/chv/banks"; E="$DATA/chv/eval/dev"; RUN="$DATA/chv/runs/writer_${NAME}_s${SEED}"; P="$E/$NAME"; mkdir -p "$P"
# shellcheck disable=SC2086
"$PY_CHV" -m chv.scripts.train_writer --model "$PI0" --bank "$B/train.jsonl" --episodes "$B/train_episodes.jsonl" \
    --reward_mode chv --returns "$RETURNS" --seed "$SEED" --updates "$UPDATES" --save_every 25 $ARGS --out "$RUN"
for u in 25 "$UPDATES"; do
  "$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --model "$PI0" --lora "$RUN/update_$u" \
      --name "${NAME}_u$u" --out "$P/${NAME}_u$u.jsonl"
done
for scope in span all; do
  flag=(); [ "$scope" = all ] && flag=(--all_tokens)
  "$PY_CHV" -m chv.scripts.score_skills --bank "$B/dev.jsonl" --skills "$E/sft.jsonl" "$P"/${NAME}_u*.jsonl \
      --scorer "$PI0" "${flag[@]}" --out "$P/deltas_$scope.jsonl"
  "$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/dev.jsonl" --deltas "$P/deltas_$scope.jsonl" --chv "${NAME}_u$UPDATES" \
      --baseline sft --extra "${NAME}_u25" --returns "$RETURNS" --out "$P/report_${RETURNS}_$scope.json"
done
