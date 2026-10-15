#!/usr/bin/env bash
#SBATCH -J chv-knn
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# State-conditioned selection with a fixed library (chv/DIAG_KNN_PLAN.md): build the library from
# training data, score it on the training and dev banks, analyze on dev. Does not touch the audit bank.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; L="$DATA/chv/eval/knn"; mkdir -p "$L"
K() { "$PY_CHV" -m chv.scripts.knn_selector "$@"; }
K sources --episodes "$B/train_episodes.jsonl" --out_dir "$L"
W() { "$PY_CHV" -m chv.scripts.write_skills "$@"; }
W --sources "$L/src_strong.jsonl" --model "$ANNOTATOR_MODEL" --name lib_strong --out "$L/lib_strong.jsonl"
W --sources "$L/src_sft.jsonl" --model "$PI0" --name lib_sft --out "$L/lib_sft.jsonl"
W --sources "$L/src_noexp.jsonl" --model "$ANNOTATOR_MODEL" --no_experience --n 4 --temperature 1.0 --seed 1 \
    --name lib_noexp --out "$L/lib_noexp.jsonl"
K library --skills "$L/lib_strong.jsonl" "$L/lib_sft.jsonl" "$L/lib_noexp.jsonl" --out "$L/library.jsonl"
K score --bank "$B/train.jsonl" --library "$L/library.jsonl" --scorer "$PI0" --out "$L/train_deltas.jsonl"
K score --bank "$B/dev.jsonl" --library "$L/library.jsonl" --scorer "$PI0" --out "$L/dev_deltas.jsonl"
K analyze --library "$L/library.jsonl" --train_bank "$B/train.jsonl" --train_deltas "$L/train_deltas.jsonl" \
    --eval_bank "$B/dev.jsonl" --eval_deltas "$L/dev_deltas.jsonl" --returns "$RETURNS" --out "$L/report_dev.json"
