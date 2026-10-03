#!/usr/bin/env bash
#SBATCH -J chv-retriever
#SBATCH -t 24:00:00
#SBATCH --mem=128G
#SBATCH -c 8
# GPU flags are passed on the command line: sbatch $SLURM_PARTITION $SLURM_GPU chv/ice/retriever.sbatch
# Prints the node name; point SEARCH_URL at http://<node>:8000/retrieve in the other jobs.
source "${SLURM_SUBMIT_DIR:-$(pwd)}/chv/ice/config.sh"   # submit from the repo root
cd "$CHV_ROOT"
echo "retriever on $(hostname)"
conda run -n "$CONDA_RETRIEVER" python examples/search/retriever/retrieval_server.py \
    --index_path "$DATA/searchR1/e5_Flat.index" --corpus_path "$DATA/searchR1/wiki-18.jsonl" \
    --topk 3 --retriever_name e5 --retriever_model intfloat/e5-base-v2 --faiss_gpu --port 8000
