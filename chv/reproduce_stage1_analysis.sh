#!/usr/bin/env bash
# Recompute every Stage-1 analysis from the committed data in results/ (CPU only, no GPU, retriever or model) and
# compare each recomputed report with the committed one (chv.scripts.compare_reports); then regenerate the report
# tables (byte-compared with results/STAGE1_TABLES.md) and figures (results/figures).
#
#   bash chv/reproduce_stage1_analysis.sh                 # all analyses except the power simulation (~10-20 min)
#   POWER=1 bash chv/reproduce_stage1_analysis.sh         # also the power simulation (about 1-2 CPU-hours)
#   PY=/path/to/python OUT=/tmp/stage1_check bash chv/reproduce_stage1_analysis.sh
#
# Inputs (all committed): fork banks with their continuation returns (results/banks), and the per-sibling Delta
# scores of every writer (deltas*.jsonl next to each report). Writing skills and scoring them need the GPU jobs in
# chv/ice/ (see chv/README.md); their outputs are what is committed here.
# Exit status 1 if any recomputed report differs from the committed one.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
R=results; B=$R/banks; OUT=${OUT:-$(mktemp -d)}; mkdir -p "$OUT"
FAIL=0
LOG=$OUT/stderr.log; : > "$LOG"   # library warnings and tracebacks
HA() { "$PY" -m chv.scripts.analyze_ha "$@" > /dev/null 2>> "$LOG"; }
CMP() { [ -f "$1" ] || { echo "MISSING $1 (see $LOG)"; FAIL=1; return; }
        "$PY" -m chv.scripts.compare_reports "$1" "$2" 2>> "$LOG" || FAIL=1; }
SEEDS=(chv_s17 chv_s29 chv_s43); LIK=(likelihood_s17 likelihood_s29 likelihood_s43)
echo "output: $OUT"

# ---- calibration: R pilot and split-half reliability (STAGE1_RESULTS.md Sec. 2) -------------
"$PY" -m chv.scripts.r_pilot --bank "$B/pilot.jsonl" --out "$OUT/r_choice.json" > /dev/null 2>> "$LOG"; CMP "$OUT/r_choice.json" "$B/r_choice.json"
"$PY" -m chv.scripts.coverage_report --bank "$B/audit.jsonl" > "$OUT/reliability_audit.json" 2>> "$LOG"
CMP "$OUT/reliability_audit.json" "$R/audit_final/primary/reliability.json"
"$PY" -m chv.scripts.coverage_report --bank "$B/dev.jsonl" > "$OUT/reliability_dev.json" 2>> "$LOG"
CMP "$OUT/reliability_dev.json" "$R/stage1_rep/dev/reliability.json"

mkdir -p "$OUT/return_gaps"   # return-gap distribution of the HA labels (preregistration Sec. 1)
for b in audit dev; do for ret in f1 em; do
  f="return_gaps_${b}_$ret.json"
  "$PY" -m chv.scripts.return_gaps --bank "$B/$b.jsonl" --returns "$ret" --out "$OUT/return_gaps/$f" > /dev/null 2>> "$LOG"
  CMP "$OUT/return_gaps/$f" "$R/return_gaps/$f"
done; done

# ---- primary analysis on the audit, original writers (AUDIT_RESULTS.md Sec. 1) ---------------
primary() {  # $1 bank, $2 deltas, $3 committed dir, $4 output dir, $5 = audit to run the outcome check
  local bank=$1 d=$2 c=$3 o=$4; mkdir -p "$o"
  HA --bank "$bank" --deltas "$d" --chv "${SEEDS[@]}" --baseline sft --extra "${LIK[@]}" --returns f1 --out "$o/report_primary_f1.json"
  CMP "$o/report_primary_f1.json" "$c/report_primary_f1.json"
  for s in 17 29 43; do
    HA --bank "$bank" --deltas "$d" --chv "${SEEDS[@]}" --baseline "likelihood_s$s" --returns f1 \
       --out "$o/report_secondary_vs_likelihood_s$s.json"
    CMP "$o/report_secondary_vs_likelihood_s$s.json" "$c/report_secondary_vs_likelihood_s$s.json"
  done
  HA --bank "$bank" --deltas "$d" --chv "${SEEDS[@]}" --baseline sft --returns em --out "$o/report_sensitivity_em.json"
  CMP "$o/report_sensitivity_em.json" "$c/report_sensitivity_em.json"
  if [ "${5:-}" = audit ]; then
    "$PY" -m chv.scripts.outcome_check --bank "$bank" --deltas "$d" --writers "${SEEDS[@]}" "${LIK[@]}" --baseline sft \
        --out "$o/outcome.json" > /dev/null 2>> "$LOG"
    CMP "$o/outcome.json" "$c/outcome.json"
  fi
}
primary "$B/audit.jsonl" "$R/audit_final/primary/deltas.jsonl" "$R/audit_final/primary" "$OUT/audit_final/primary" audit

# ---- audit diagnostics (AUDIT_RESULTS.md Sec. 3) and kNN selection (Sec. 2) ------------------
D=$R/audit_final/diag; OD=$OUT/audit_final/diag; mkdir -p "$OD"
pairs="state_exp:state_noexp state_noexp:noexp_greedy state_exp:strong strong:noexp_greedy strong:strong_shuffled
       strong:fixed_generic strong:sft strong:none noexp_greedy:none state_noexp:none state_exp:none strong_shuffled:none
       strong_shuffled:noexp_greedy ctrl_best:ctrl_shuffled ctrl_worst:ctrl_shuffled ctrl_answer:ctrl_shuffled"
for scope in span all; do
  for p in $pairs; do
    f="report_${scope}_${p%%:*}_vs_${p##*:}.json"
    HA --bank "$B/audit.jsonl" --deltas "$D/deltas_$scope.jsonl" --chv "${p%%:*}" --baseline "${p##*:}" --returns f1 --out "$OD/$f"
    CMP "$OD/$f" "$D/$f"
  done
  f="noleak_${scope}_state_exp_vs_state_noexp.json"
  HA --bank "$D/audit_noleak.jsonl" --deltas "$D/deltas_$scope.jsonl" --chv state_exp --baseline state_noexp --returns f1 --out "$OD/$f"
  CMP "$OD/$f" "$D/$f"
done
"$PY" -m chv.scripts.outcome_check --bank "$B/audit.jsonl" --deltas "$D/deltas_span.jsonl" \
    --writers sft strong strong_shuffled fixed_generic noexp_greedy state_noexp state_exp ctrl_best ctrl_answer --baseline none \
    --out "$OD/outcome_vs_none.json" > /dev/null 2>> "$LOG"
CMP "$OD/outcome_vs_none.json" "$D/outcome_vs_none.json"
L=$R/knn_dev; mkdir -p "$OUT/audit_final/knn"
"$PY" -m chv.scripts.knn_selector analyze --library "$L/library.jsonl" --train_bank "$B/train.jsonl" \
    --train_deltas "$L/train_deltas.jsonl" --eval_bank "$B/audit.jsonl" --eval_deltas "$R/audit_final/knn/audit_deltas.jsonl" \
    --returns f1 --split auto --out "$OUT/audit_final/knn/report_audit.json" > /dev/null 2>> "$LOG"
CMP "$OUT/audit_final/knn/report_audit.json" "$R/audit_final/knn/report_audit.json"

# ---- dev reports (STAGE1_RESULTS.md Sec. 4) --------------------------------------------------
mkdir -p "$OUT/dev/controls_span"
HA --bank "$B/dev.jsonl" --deltas "$R/dev/deltas.jsonl" --chv "${SEEDS[@]}" --baseline sft --extra "${LIK[@]}" --returns f1 \
   --out "$OUT/dev/report_f1.json"
CMP "$OUT/dev/report_f1.json" "$R/dev/report_f1.json"
HA --bank "$B/dev.jsonl" --deltas "$R/dev/controls_span/deltas.jsonl" --chv ctrl_best --baseline ctrl_shuffled \
   --extra ctrl_answer ctrl_worst sft "${SEEDS[@]}" "${LIK[@]}" same_question_s17 trajectory_s17 --returns f1 \
   --out "$OUT/dev/controls_span/report_f1.json"
CMP "$OUT/dev/controls_span/report_f1.json" "$R/dev/controls_span/report_f1.json"

# ---- D1 answer-masked sources (STAGE1_RESULTS.md Sec. 5) -------------------------------------
M=$R/stage1_completion/masked; OM=$OUT/masked; mkdir -p "$OM"
A=(--bank "$B/dev.jsonl" --deltas "$M/deltas.jsonl" --returns f1)
HA "${A[@]}" --chv chv_s17_masked chv_s29_masked chv_s43_masked --baseline sft_masked \
   --extra likelihood_s17_masked likelihood_s29_masked likelihood_s43_masked same_question_s17_masked trajectory_s17_masked \
   --out "$OM/report_masked_chv_vs_sft.json"
CMP "$OM/report_masked_chv_vs_sft.json" "$M/report_masked_chv_vs_sft.json"
HA "${A[@]}" --chv "${SEEDS[@]}" --baseline sft --extra "${LIK[@]}" same_question_s17 trajectory_s17 \
   --out "$OM/report_unmasked_chv_vs_sft.json"
CMP "$OM/report_unmasked_chv_vs_sft.json" "$M/report_unmasked_chv_vs_sft.json"
for w in sft "${SEEDS[@]}" "${LIK[@]}" same_question_s17 trajectory_s17; do
  HA "${A[@]}" --chv "${w}_masked" --baseline "$w" --out "$OM/report_${w}_masked_vs_unmasked.json"
  CMP "$OM/report_${w}_masked_vs_unmasked.json" "$M/report_${w}_masked_vs_unmasked.json"
done
unmasked=(); masked=()
for w in sft "${SEEDS[@]}" "${LIK[@]}" same_question_s17 trajectory_s17; do
  masked+=("$M/${w}_masked.jsonl")
  case $w in same_question_s17|trajectory_s17) unmasked+=("$R/dev/controls_span/$w.jsonl") ;; *) unmasked+=("$R/dev/$w.jsonl") ;; esac
done
"$PY" -m chv.scripts.skill_stats --sources "$B/dev_sources.jsonl" --skills "${unmasked[@]}" "${masked[@]}" \
    --out "$OM/skill_stats.json" > /dev/null 2>> "$LOG"
CMP "$OM/skill_stats.json" "$M/skill_stats.json"

# ---- corrected-bank replication (STAGE1_REPLICATION_RESULTS.md) -----------------------------
primary "$B/dev.jsonl" "$R/stage1_rep/dev/deltas.jsonl" "$R/stage1_rep/dev" "$OUT/stage1_rep/dev"
primary "$B/audit.jsonl" "$R/stage1_rep/audit/deltas.jsonl" "$R/stage1_rep/audit" "$OUT/stage1_rep/audit" audit

# ---- D2 power simulation (STAGE1_RESULTS.md Sec. 6), optional --------------------------------
if [ "${POWER:-0}" = 1 ]; then
  P=$R/stage1_completion/power
  "$PY" -m chv.scripts.power_sim --bank "$B/pilot.jsonl" --returns em --seed 0 --out "$OUT/power_pilot_em.json" > /dev/null 2>> "$LOG"
  CMP "$OUT/power_pilot_em.json" "$P/power_pilot_em.json"
  "$PY" -m chv.scripts.power_sim --bank "$B/dev.jsonl" --returns f1 --seed 0 --out "$OUT/power_dev_f1.json" > /dev/null 2>> "$LOG"
  CMP "$OUT/power_dev_f1.json" "$P/power_dev_f1.json"
fi

# ---- tables and figures for the report -------------------------------------------------------
"$PY" -m chv.scripts.stage1_tables --results "$R" --out "$OUT/STAGE1_TABLES.md" > /dev/null 2>> "$LOG" && \
  { cmp -s "$OUT/STAGE1_TABLES.md" "$R/STAGE1_TABLES.md" && echo "same $R/STAGE1_TABLES.md" || { echo "DIFF $R/STAGE1_TABLES.md"; FAIL=1; }; }

"$PY" -m chv.scripts.stage1_figures --results "$R" --out "$OUT/figures" > /dev/null 2>> "$LOG"
n=$(ls "$OUT"/figures/fig_*.pdf 2>/dev/null | wc -l)
[ "$n" -eq 5 ] && echo "figures: 5 drawn in $OUT/figures (compare visually with $R/figures)" || { echo "FIGURES FAILED ($n of 5, see $LOG)"; FAIL=1; }

[ "$FAIL" = 0 ] && echo "ALL REPORTS REPRODUCED" || echo "SOME REPORTS DIFFER (see DIFF lines)"
exit "$FAIL"
