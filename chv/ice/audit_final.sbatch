#!/usr/bin/env bash
#SBATCH -J chv-audit-final
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 05:00:00
#SBATCH -o slurm-%x-%j.out
# The one final audit evaluation (chv/AUDIT_FINAL.md). Runs once: refuses to start if the output exists.
#   1. preregistered primary analysis (Amendment 1: F1 returns) + secondary baseline + outcome check
#   2. kNN selection diagnostic exactly as chv/DIAG_KNN_PLAN.md
#   3. diagnostic conditions used in the report
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; A="$DATA/chv/eval/audit_final"; P="$A/primary"; K="$A/knn"; D="$A/diag"
[ -e "$A" ] && { echo "audit output exists: $A (the audit evaluation runs once)"; exit 1; }
mkdir -p "$P" "$K" "$D"
sha256sum -c chv/AUDIT_MANIFEST.sha256 > "$A/code_check.txt"   # code version frozen in git
RUNS="$DATA/chv/runs"; LIB="$DATA/chv/eval/knn"
sha256sum "$B"/audit.jsonl "$B"/audit_sources.jsonl "$B"/train.jsonl "$LIB"/library.jsonl "$LIB"/train_deltas.jsonl \
    "$PI0"/config.json "$PI0"/*.safetensors "$RUNS"/writer_{chv,likelihood}_s{17,29,43}/update_100/adapter_model.safetensors \
    > "$A/inputs.sha256"
PY="$PY_CHV"; W() { "$PY" -m chv.scripts.write_skills --sources "$B/audit_sources.jsonl" "$@"; }

# ---- 1. primary (preregistered) ------------------------------------------------------------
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

# ---- 2. kNN selection (DIAG_KNN_PLAN.md, unchanged) -----------------------------------------
"$PY" -m chv.scripts.knn_selector score --bank "$B/audit.jsonl" --library "$LIB/library.jsonl" --scorer "$PI0" \
    --out "$K/audit_deltas.jsonl"
"$PY" -m chv.scripts.knn_selector analyze --library "$LIB/library.jsonl" --train_bank "$B/train.jsonl" \
    --train_deltas "$LIB/train_deltas.jsonl" --eval_bank "$B/audit.jsonl" --eval_deltas "$K/audit_deltas.jsonl" \
    --returns f1 --split auto --out "$K/report_audit.json"

# ---- 3. diagnostics --------------------------------------------------------------------------
W --model "$ANNOTATOR_MODEL" --name strong --out "$D/strong.jsonl"
W --model "$ANNOTATOR_MODEL" --no_experience --name noexp_greedy --out "$D/noexp_greedy.jsonl"
W --model "$ANNOTATOR_MODEL" --state_bank "$B/audit.jsonl" --no_experience --name state_noexp --out "$D/state_noexp.jsonl"
W --model "$ANNOTATOR_MODEL" --state_bank "$B/audit.jsonl" --name state_exp --out "$D/state_exp.jsonl"
"$PY" -m chv.scripts.derived_skills --bank "$B/audit.jsonl" --skills "$D/strong.jsonl" --name strong --out_dir "$D"
"$PY" -m chv.scripts.control_skills --bank "$B/audit.jsonl" --returns f1 --out_dir "$D"
"$PY" - "$D" "$B/audit.jsonl" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
rows = [json.loads(l) for l in (d / "strong.jsonl").read_text().splitlines()]
(d / "none.jsonl").write_text("".join(json.dumps({**r, "writer": "none", "skill": "", "raw": ""}) + "\n" for r in rows))
leak = sorted({json.loads(l)["target_fork_id"] for w in ("state_noexp", "state_exp")
               for l in (d / f"{w}.jsonl").read_text().splitlines() if json.loads(l).get("mentions_target_gold")})
(d / "leak_ids.json").write_text(json.dumps(leak))
keep = [l for l in Path(sys.argv[2]).read_text().splitlines() if json.loads(l)["fork_id"] not in set(leak)]
(d / "audit_noleak.jsonl").write_text("\n".join(keep) + "\n")
print({"states_with_gold_mention_union": len(leak), "states_kept": len(keep)})
PY
diag=("$P/sft.jsonl" "$D/strong.jsonl" "$D/strong_shuffled.jsonl" "$D/fixed_generic.jsonl" "$D/noexp_greedy.jsonl"
      "$D/state_noexp.jsonl" "$D/state_exp.jsonl" "$D/none.jsonl" "$D"/ctrl_*.jsonl)
pairs="state_exp:state_noexp state_noexp:noexp_greedy state_exp:strong strong:noexp_greedy strong:strong_shuffled
       strong:fixed_generic strong:sft strong:none noexp_greedy:none state_noexp:none state_exp:none strong_shuffled:none
       strong_shuffled:noexp_greedy ctrl_best:ctrl_shuffled ctrl_worst:ctrl_shuffled ctrl_answer:ctrl_shuffled"
for scope in span all; do
  flag=(); [ "$scope" = all ] && flag=(--all_tokens)
  "$PY" -m chv.scripts.score_skills --bank "$B/audit.jsonl" --skills "${diag[@]}" --scorer "$PI0" "${flag[@]}" --out "$D/deltas_$scope.jsonl"
  for p in $pairs; do
    "$PY" -m chv.scripts.analyze_ha --bank "$B/audit.jsonl" --deltas "$D/deltas_$scope.jsonl" --chv "${p%%:*}" \
        --baseline "${p##*:}" --returns f1 --out "$D/report_${scope}_${p%%:*}_vs_${p##*:}.json"
  done
  "$PY" -m chv.scripts.analyze_ha --bank "$D/audit_noleak.jsonl" --deltas "$D/deltas_$scope.jsonl" --chv state_exp \
      --baseline state_noexp --returns f1 --out "$D/noleak_${scope}_state_exp_vs_state_noexp.json"
done
"$PY" -m chv.scripts.outcome_check --bank "$B/audit.jsonl" --deltas "$D/deltas_span.jsonl" \
    --writers sft strong strong_shuffled fixed_generic noexp_greedy state_noexp state_exp ctrl_best ctrl_answer --baseline none \
    --out "$D/outcome_vs_none.json"
touch "$A/DONE"
