#!/usr/bin/env bash
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -J chv-banks
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
# STAGE=pilot (64 states, K=8, 32 continuations; chooses R) | banks (train K=4, dev and audit K=8)
#       | train (rebuild only the training bank, e.g. after the stratified --limit fix) | dev | audit (one bank each,
#       so that the larger models of chv/scale/ fit the 16 h job limit)
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.45
B="$DATA/chv/banks"; mkdir -p "$B"
run() { "$PY_CHV" -m chv.scripts.build_bank --splits "$DATA/chv/splits.json" --questions "$DATA/chv/questions.jsonl" \
          --model "$PI0" --search_url "$SEARCH_URL" "$@"; }
case "${STAGE:?set STAGE}" in
  pilot) run --pool pilot --K 8 --R 32 --out "$B/pilot.jsonl"
         "$PY_CHV" -m chv.scripts.r_pilot --bank "$B/pilot.jsonl" --out "$B/r_choice.json" ;;
  banks) R=$("$PY_CHV" -c "import json;print(json.load(open('$B/r_choice.json'))['R'])")
         run --pool train --limit 640 --K 4 --R "$R" --out "$B/train.jsonl" --episodes_out "$B/train_episodes.jsonl"
         run --pool dev_target --K 8 --R "$R" --out "$B/dev.jsonl" --sources_out "$B/dev_sources.jsonl"
         run --pool audit_target --K 8 --R "$R" --outcome_R "$R" --out "$B/audit.jsonl" --sources_out "$B/audit_sources.jsonl" ;;
  train) R=$("$PY_CHV" -c "import json;print(json.load(open('$B/r_choice.json'))['R'])")
         run --pool train --limit 640 --K 4 --R "$R" --out "$B/train.jsonl" --episodes_out "$B/train_episodes.jsonl" ;;
  dev)   R=$("$PY_CHV" -c "import json;print(json.load(open('$B/r_choice.json'))['R'])")
         run --pool dev_target --K 8 --R "$R" --out "$B/dev.jsonl" --sources_out "$B/dev_sources.jsonl" ;;
  audit) R=$("$PY_CHV" -c "import json;print(json.load(open('$B/r_choice.json'))['R'])")
         run --pool audit_target --K 8 --R "$R" --outcome_R "$R" --out "$B/audit.jsonl" --sources_out "$B/audit_sources.jsonl" ;;
  *)     echo "unknown STAGE=$STAGE"; exit 1 ;;
esac
