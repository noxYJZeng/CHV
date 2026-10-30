#!/usr/bin/env bash
#SBATCH -J chv-stage1-rep-eval
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
# Stage-1 corrected-bank replication, evaluation (chv/STAGE1_REPLICATION.md, fixed before the writers were trained).
# Writers runs/writer_{chv,likelihood}_s{17,29,43}_fixbank/update_100 and the SFT writer; dev, then the audit primary
# section of chv/ice/audit_final.sbatch unchanged (second use of the audit bank, exploratory). Runs once.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; RUNS="$DATA/chv/runs"; O="$DATA/chv/eval/stage1_rep"; TAG=_fixbank
[ -e "$O" ] && { echo "REFUSED: $O exists (runs once)"; exit 1; }
for s in 17 29 43; do for m in chv likelihood; do
  [ -f "$RUNS/writer_${m}_s${s}${TAG}/update_100/adapter_model.safetensors" ] || { echo "missing writer ${m}_s${s}${TAG}"; exit 1; }
done; done
mkdir -p "$O/dev" "$O/audit"
git rev-parse HEAD > "$O/commit.txt" 2>/dev/null || true
sha256sum "$B"/{dev,dev_sources,audit,audit_sources,train,train_episodes}.jsonl "$PI0"/*.safetensors \
    "$RUNS"/writer_{chv,likelihood}_s{17,29,43}${TAG}/update_100/adapter_model.safetensors > "$O/inputs.sha256"
for SPLIT in dev audit; do
  P="$O/$SPLIT"; W() { "$PY_CHV" -m chv.scripts.write_skills --sources "$B/${SPLIT}_sources.jsonl" "$@"; }
  W --model "$PI0" --name sft --out "$P/sft.jsonl"
  for s in 17 29 43; do for m in chv likelihood; do
    W --model "$PI0" --lora "$RUNS/writer_${m}_s${s}${TAG}/update_100" --name "${m}_s${s}" --out "$P/${m}_s${s}.jsonl"
  done; done
  "$PY_CHV" -m chv.scripts.score_skills --bank "$B/$SPLIT.jsonl" --skills "$P"/sft.jsonl "$P"/chv_s*.jsonl "$P"/likelihood_s*.jsonl \
      --scorer "$PI0" --out "$P/deltas.jsonl"
  "$PY_CHV" -m chv.scripts.coverage_report --bank "$B/$SPLIT.jsonl" > "$P/reliability.json"
  REL=$("$PY_CHV" -c "import json;r=json.load(open('$P/reliability.json'))['f1']['split_half_R8'];print(int(r['agreement']>=0.8 and r['coverage']>=0.5))")
  RELFLAG=(); [ "$REL" = 1 ] && RELFLAG=(--reliability_ok)
  echo "$SPLIT F1 split-half reliability met: $REL" | tee "$P/reliability_flag.txt"
  "$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/$SPLIT.jsonl" --deltas "$P/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 --baseline sft \
      --extra likelihood_s17 likelihood_s29 likelihood_s43 --returns f1 "${RELFLAG[@]}" --out "$P/report_primary_f1.json"
  for s in 17 29 43; do
    "$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/$SPLIT.jsonl" --deltas "$P/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 \
        --baseline "likelihood_s$s" --returns f1 --out "$P/report_secondary_vs_likelihood_s$s.json"
  done
  "$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/$SPLIT.jsonl" --deltas "$P/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 --baseline sft \
      --returns em --out "$P/report_sensitivity_em.json"
  if [ "$SPLIT" = audit ]; then
    "$PY_CHV" -m chv.scripts.outcome_check --bank "$B/audit.jsonl" --deltas "$P/deltas.jsonl" \
        --writers chv_s17 chv_s29 chv_s43 likelihood_s17 likelihood_s29 likelihood_s43 --baseline sft --out "$P/outcome.json"
    cmp -s "$P/sft.jsonl" "$DATA/chv/eval/audit_final/primary/sft.jsonl" && echo "SFT audit skills identical to audit_final" \
        | tee "$P/sft_check.txt" || echo "SFT audit skills differ from audit_final" | tee "$P/sft_check.txt"
  fi
done
touch "$O/DONE"
