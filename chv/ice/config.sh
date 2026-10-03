# Shared settings for the ICE job scripts. Edit once, then `source chv/ice/config.sh`.
# The Slurm partition/QoS/GPU strings below are placeholders: check `sinfo` and the ICE docs.
export CHV_ROOT=${CHV_ROOT:-$HOME/CHV}                    # this repository
export DATA=${DATA:-$HOME/scratch/chv_data}               # large files: corpus, index, banks, runs
export PI0=${PI0:-$DATA/models/qwen3-1.7b-seed-sft}       # warm-start checkpoint (pi_0)
export SEARCH_URL=${SEARCH_URL:-http://127.0.0.1:8000/retrieve}
export CONDA_SEED=${CONDA_SEED:-seed}                     # SEED README: python 3.12, vllm 0.11.0
export CONDA_RETRIEVER=${CONDA_RETRIEVER:-retriever}      # SEED README: python 3.10, faiss-gpu 1.8.0
export SLURM_GPU=${SLURM_GPU:-"--gres=gpu:H100:1"}        # placeholder
export SLURM_PARTITION=${SLURM_PARTITION:-""}             # e.g. "-p <gpu partition>"
