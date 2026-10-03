#!/usr/bin/env bash
#SBATCH -J chv-banks
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o slurm-%x-%j.out
# STAGE=smoke (4 questions) | pilot (choose R) | banks (train K=4, dev and audit K=8)
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"
cd "$CHV_ROOT"
B="$DATA/chv/banks"
run() { "$PY_CHV" -m chv.scripts.build_bank --splits "$DATA/chv/splits.json" --questions "$DATA/chv/questions.jsonl" \
          --model "$PI0" --search_url "$SEARCH_URL" "$@"; }
case "${STAGE:?set STAGE}" in
  smoke) run --pool pilot --limit 4 --K 2 --R 2 --out "$B/smoke.jsonl" ;;
  pilot) run --pool pilot --K 8 --R 32 --out "$B/pilot.jsonl"
         "$PY_CHV" -m chv.scripts.r_pilot --bank "$B/pilot.jsonl" --out "$B/r_choice.json" ;;
  banks) R=$("$PY_CHV" -c "import json;print(json.load(open('$B/r_choice.json'))['R'])")
         run --pool train --limit 640 --K 4 --R "$R" --out "$B/train.jsonl" --episodes_out "$B/train_episodes.jsonl"
         run --pool dev_target --K 8 --R "$R" --out "$B/dev.jsonl" --sources_out "$B/dev_sources.jsonl"
         run --pool audit_target --K 8 --R "$R" --outcome_R "$R" --out "$B/audit.jsonl" --sources_out "$B/audit_sources.jsonl" ;;
esac
