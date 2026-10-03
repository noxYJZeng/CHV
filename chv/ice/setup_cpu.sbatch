#!/bin/bash -l
#SBATCH -J chv-data
#SBATCH -p ice-cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
# CPU only: import check (setup_envs.sh) and data preparation (prepare_data.sh).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
bash chv/ice/setup_envs.sh
bash chv/ice/prepare_data.sh
echo "SETUP_AND_DATA_DONE"
