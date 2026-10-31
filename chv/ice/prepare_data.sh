#!/usr/bin/env bash
# CPU only (login node or ice-cpu): Search-R1 train/test parquet and the Stage-1 question pools.
set -euo pipefail
cd "$(dirname "$0")/../.."
source chv/ice/config.sh
mkdir -p "$DATA/searchR1" "$DATA/chv/banks"
"$PY_CHV" examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir "$DATA/searchR1"
"$PY_CHV" -m chv.splits --train_parquet "$DATA/searchR1/train.parquet" --out "$DATA/chv/splits.json" \
    --questions_out "$DATA/chv/questions.jsonl"
