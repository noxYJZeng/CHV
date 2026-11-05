#!/usr/bin/env bash
#SBATCH -J chv-stage1-power
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
# Stage-1 power and interval-width simulation (chv/scripts/power_sim.py; chv/STAGE1_COMPLETION.md).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; O="$DATA/chv/eval/stage1_power"; mkdir -p "$O"
git rev-parse HEAD > "$O/commit.txt" 2>/dev/null || true
sha256sum "$B/pilot.jsonl" "$B/dev.jsonl" > "$O/inputs.sha256"
"$PY_CHV" -m chv.scripts.power_sim --bank "$B/pilot.jsonl" --returns em --seed 0 --out "$O/power_pilot_em.json"
# simulated audit size = this run's audit bank (line count only; chv/scale/PLAN.md Amendment A1); 300 at 1.7B
N=300; [ -f "$B/audit.jsonl" ] && N=$(wc -l < "$B/audit.jsonl" | tr -d ' ')
"$PY_CHV" -m chv.scripts.power_sim --bank "$B/dev.jsonl" --returns f1 --seed 0 --n_states "$N" --out "$O/power_dev_f1.json"
