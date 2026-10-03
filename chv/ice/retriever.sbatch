#!/usr/bin/env bash
#SBATCH -J chv-retriever
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:l40s:2
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 16:00:00
#SBATCH -o slurm-%x-%j.out
# E5 flat index (~64 GB) sharded over two L40S. Writes its URL to $RETRIEVER_URL_FILE for other jobs.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"
cd "$CHV_ROOT"
echo "http://$(hostname):8000/retrieve" > "$RETRIEVER_URL_FILE"
"$PY_RET" examples/search/retriever/retrieval_server.py --index_path "$SEARCHR1_DIR/e5_Flat.index" \
    --corpus_path "$SEARCHR1_DIR/wiki-18.jsonl" --topk 3 --retriever_name e5 --retriever_model intfloat/e5-base-v2 \
    --faiss_gpu --port 8000
