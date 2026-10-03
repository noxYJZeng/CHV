#!/usr/bin/env bash
# CPU only: download Search-R1 data, corpus and E5 index; build CHV question pools.
# The index is tens of GB; check scratch quota first.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$CHV_ROOT"
mkdir -p "$DATA/searchR1" "$DATA/chv/banks"

conda run -n "$CONDA_SEED" python examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir "$DATA/searchR1"
conda run -n "$CONDA_RETRIEVER" python examples/search/searchr1_download.py --local_dir "$DATA/searchR1"
cat "$DATA"/searchR1/part_* > "$DATA/searchR1/e5_Flat.index"
gzip -dk "$DATA/searchR1/wiki-18.jsonl.gz"

conda run -n "$CONDA_SEED" python -m chv.splits --train_parquet "$DATA/searchR1/train.parquet" \
    --out "$DATA/chv/splits.json" --questions_out "$DATA/chv/questions.jsonl"
