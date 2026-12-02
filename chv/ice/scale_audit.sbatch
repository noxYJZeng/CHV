#!/usr/bin/env bash
#SBATCH -J chv-scale-audit
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out
# The one audit evaluation of a model-scale extension (chv/scale/PLAN.md Sec. 5). Submit through
# `PHASE=audit bash chv/ice/submit_scale.sh`, which sets DATA, PI0 and the GPU. Runs once: refuses to start if the
# output exists, if the dev analyses of PLAN.md Sec. 4 are missing, or if chv/ has uncommitted changes.
#   1. primary analysis exactly as chv/ice/audit_final.sbatch Sec. 1 (F1, reliability flag, secondary, EM, outcome)
#   2. label-leaking controls and the no-skill condition (as audit_final.sbatch Sec. 3, controls only)
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
: "${SCALE:?submit through chv/ice/submit_scale.sh}"
B="$DATA/chv/banks"; E="$DATA/chv/eval"; A="$E/scale_audit"; P="$A/primary"; D="$A/controls"; RUNS="$DATA/chv/runs"
[ -e "$A" ] && { echo "REFUSED: $A exists (the audit evaluation runs once)"; exit 1; }
for f in "$E/dev/report_f1.json" "$E/dev/controls_span/report_f1.json" "$E/post_audit_masked/report_masked_chv_vs_sft.json" \
         "$E/post_audit_power/power_dev_f1.json"; do
  [ -f "$f" ] || { echo "REFUSED: $f missing (dev analyses come first, PLAN.md Sec. 4)"; exit 1; }
done
git diff --quiet HEAD -- chv || { echo "REFUSED: uncommitted changes in chv/"; exit 1; }
for s in 17 29 43; do for m in chv likelihood; do
  [ -f "$RUNS/writer_${m}_s${s}/update_100/adapter_model.safetensors" ] || { echo "missing writer ${m}_s${s}"; exit 1; }
done; done
mkdir -p "$P" "$D"
{ echo "scale $SCALE base $BASE_MODEL"; git rev-parse HEAD; } > "$A/commit.txt"
sha256sum "$B"/audit.jsonl "$B"/audit_sources.jsonl "$PI0"/config.json "$PI0"/*.safetensors \
    "$RUNS"/writer_{chv,likelihood}_s{17,29,43}/update_100/adapter_model.safetensors > "$A/inputs.sha256"
PY="$PY_CHV"; W() { "$PY" -m chv.scripts.write_skills --sources "$B/audit_sources.jsonl" "$@"; }

# ---- 1. primary (preregistered design, unchanged) -------------------------------------------
W --model "$PI0" --name sft --out "$P/sft.jsonl"
for s in 17 29 43; do for m in chv likelihood; do
  W --model "$PI0" --lora "$RUNS/writer_${m}_s${s}/update_100" --name "${m}_s${s}" --out "$P/${m}_s${s}.jsonl"
done; done
"$PY" -m chv.scripts.score_skills --bank "$B/audit.jsonl" --skills "$P"/sft.jsonl "$P"/chv_s*.jsonl "$P"/likelihood_s*.jsonl \
    --scorer "$PI0" --out "$P/deltas.jsonl"
"$PY" -m chv.scripts.coverage_report --bank "$B/audit.jsonl" > "$P/reliability.json"
REL=$("$PY" -c "import json;r=json.load(open('$P/reliability.json'))['f1']['split_half_R8'];print(int(r['agreement']>=0.8 and r['coverage']>=0.5))")
RELFLAG=(); [ "$REL" = 1 ] && RELFLAG=(--reliability_ok)
echo "audit F1 split-half reliability met: $REL" | tee "$P/reliability_flag.txt"
"$PY" -m chv.scripts.analyze_ha --bank "$B/audit.jsonl" --deltas "$P/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 --baseline sft \
    --extra likelihood_s17 likelihood_s29 likelihood_s43 --returns f1 "${RELFLAG[@]}" --out "$P/report_primary_f1.json"
for s in 17 29 43; do  # secondary baseline (no decision rule)
  "$PY" -m chv.scripts.analyze_ha --bank "$B/audit.jsonl" --deltas "$P/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 \
      --baseline "likelihood_s$s" --returns f1 --out "$P/report_secondary_vs_likelihood_s$s.json"
done
"$PY" -m chv.scripts.analyze_ha --bank "$B/audit.jsonl" --deltas "$P/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 --baseline sft \
    --returns em --out "$P/report_sensitivity_em.json"   # pre-amendment return, sensitivity only
"$PY" -m chv.scripts.outcome_check --bank "$B/audit.jsonl" --deltas "$P/deltas.jsonl" \
    --writers chv_s17 chv_s29 chv_s43 likelihood_s17 likelihood_s29 likelihood_s43 --baseline sft --out "$P/outcome.json"

# ---- 2. controls (diagnostic, no decision rule) ----------------------------------------------
"$PY" -m chv.scripts.control_skills --bank "$B/audit.jsonl" --returns f1 --out_dir "$D"
"$PY" - "$P/sft.jsonl" "$D/none.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
open(sys.argv[2], "w").write("".join(json.dumps({**r, "writer": "none", "skill": "", "raw": ""}) + "\n" for r in rows))
PY
"$PY" -m chv.scripts.score_skills --bank "$B/audit.jsonl" --skills "$P/sft.jsonl" "$D/none.jsonl" "$D"/ctrl_*.jsonl \
    --scorer "$PI0" --out "$D/deltas_span.jsonl"
for p in ctrl_best:ctrl_shuffled ctrl_worst:ctrl_shuffled ctrl_answer:ctrl_shuffled sft:none; do
  "$PY" -m chv.scripts.analyze_ha --bank "$B/audit.jsonl" --deltas "$D/deltas_span.jsonl" --chv "${p%%:*}" \
      --baseline "${p##*:}" --returns f1 --out "$D/report_span_${p%%:*}_vs_${p##*:}.json"
done
"$PY" -m chv.scripts.outcome_check --bank "$B/audit.jsonl" --deltas "$D/deltas_span.jsonl" \
    --writers sft ctrl_best ctrl_answer --baseline none --out "$D/outcome_vs_none.json"
touch "$A/DONE"
