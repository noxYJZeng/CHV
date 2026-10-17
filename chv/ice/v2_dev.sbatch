#!/usr/bin/env bash
#SBATCH -J chv-v2-dev
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out
# Group 2 (chv/ACTOR_PLAN.md), development only: v2_dev bank with the layer fork rule (L0 / L1 / L2+, ratios
# 1:1:2), then existing writers and controls scored on it, analysed per layer. v2_confirm is not touched.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
B="$DATA/chv/banks"; O="$DATA/chv/eval/v2_dev"; RUNS="$DATA/chv/runs"; PY="$PY_CHV"
mkdir -p "$O"
if [ ! -f "$B/v2_dev.jsonl" ]; then
  start_retriever 0
  export CHV_VLLM_GPU_UTIL=0.45
  "$PY" -m chv.scripts.build_bank --splits "$DATA/chv/splits_v2.json" --questions "$DATA/chv/questions.jsonl" \
      --pool v2_dev --fork_rule layer --layer_ratios 1,1,2 --K 8 --R 16 --outcome_R 16 --model "$PI0" \
      --search_url "$SEARCH_URL" --seed 2026 --out "$B/v2_dev.jsonl" --sources_out "$B/v2_dev_sources.jsonl"
  kill "$RETRIEVER_PID"; RETRIEVER_PID=""; unset CHV_VLLM_GPU_UTIL; sleep 20  # free the GPU for the writers
fi
W() { "$PY" -m chv.scripts.write_skills --sources "$B/v2_dev_sources.jsonl" "$@"; }
[ -f "$O/sft.jsonl" ] || W --model "$PI0" --name sft --out "$O/sft.jsonl"
for s in 17 29 43; do
  [ -f "$O/chv_s$s.jsonl" ] || W --model "$PI0" --lora "$RUNS/writer_chv_s$s/update_100" --name "chv_s$s" --out "$O/chv_s$s.jsonl"
done
[ -f "$O/strong.jsonl" ] || W --model "$ANNOTATOR_MODEL" --name strong --out "$O/strong.jsonl"
[ -f "$O/state_noexp.jsonl" ] || W --model "$ANNOTATOR_MODEL" --state_bank "$B/v2_dev.jsonl" --no_experience --name state_noexp --out "$O/state_noexp.jsonl"
[ -f "$O/state_exp.jsonl" ] || W --model "$ANNOTATOR_MODEL" --state_bank "$B/v2_dev.jsonl" --name state_exp --out "$O/state_exp.jsonl"
"$PY" -m chv.scripts.control_skills --bank "$B/v2_dev.jsonl" --returns f1 --out_dir "$O"
"$PY" - "$O" "$B/v2_dev.jsonl" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
d, bank = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in (d / "sft.jsonl").read_text().splitlines()]
(d / "none.jsonl").write_text("".join(json.dumps({**r, "writer": "none", "skill": "", "raw": ""}) + "\n" for r in rows))
forks = [json.loads(l) for l in bank.read_text().splitlines()]
for L in (0, 1, 2):
    (d / f"bank_L{L}.jsonl").write_text("".join(json.dumps(f) + "\n" for f in forks if f["layer"] == L))
print({"states_per_layer_source": sorted(Counter((f["layer"], f["data_source"]) for f in forks).items())})
PY
skills=("$O"/sft.jsonl "$O"/chv_s*.jsonl "$O"/strong.jsonl "$O"/state_noexp.jsonl "$O"/state_exp.jsonl "$O"/none.jsonl "$O"/ctrl_*.jsonl)
[ -f "$O/deltas.jsonl" ] || "$PY" -m chv.scripts.score_skills --bank "$B/v2_dev.jsonl" --skills "${skills[@]}" --scorer "$PI0" --out "$O/deltas.jsonl"
pairs="sft:none strong:sft strong:none state_exp:state_noexp state_noexp:none state_exp:none ctrl_best:ctrl_shuffled ctrl_worst:ctrl_shuffled"
for L in 0 1 2; do
  BL="$O/bank_L$L.jsonl"; [ -s "$BL" ] || continue
  "$PY" -m chv.scripts.coverage_report --bank "$BL" > "$O/coverage_L$L.json" || true
  "$PY" -m chv.scripts.analyze_ha --bank "$BL" --deltas "$O/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 --baseline sft \
      --returns f1 --out "$O/report_L${L}_chv_vs_sft.json" || true
  for p in $pairs; do
    "$PY" -m chv.scripts.analyze_ha --bank "$BL" --deltas "$O/deltas.jsonl" --chv "${p%%:*}" --baseline "${p##*:}" \
        --returns f1 --out "$O/report_L${L}_${p%%:*}_vs_${p##*:}.json" || true
  done
  "$PY" -m chv.scripts.outcome_check --bank "$BL" --deltas "$O/deltas.jsonl" \
      --writers sft chv_s17 chv_s29 chv_s43 strong state_noexp state_exp ctrl_best --baseline none \
      --out "$O/outcome_L${L}_vs_none.json" || true
done
touch "$O/DONE"
