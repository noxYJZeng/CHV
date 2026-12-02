#!/usr/bin/env bash
# Model-scale extension (chv/scale/PLAN.md): submit one phase for one scale, from the repository root on the ICE
# login node. Every job of a phase is chained with Slurm dependencies; at most two run at a time.
#   SCALE=4b PHASE=warmstart bash chv/ice/submit_scale.sh   # smoke, warm start, pi_0, R pilot, train bank, profile
#   SCALE=4b PHASE=main      bash chv/ice/submit_scale.sh   # dev + audit banks, 8 writer runs, dev analyses, power
#   SCALE=4b PHASE=audit     bash chv/ice/submit_scale.sh   # the one audit evaluation
#   SCALE=4b PHASE=writer MODE=chv SEED=29 bash chv/ice/submit_scale.sh   # more links for one unfinished writer run
# START_AT=<step> (warmstart: smoke|wsdata|sft|pilot|train|profile; main: banks|writers|dev) skips earlier steps
# whose outputs exist. Job ids are appended to $DATA/logs/scale_jobs.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
source chv/ice/scale.sh
source chv/ice/config.sh
mkdir -p "$DATA/logs" "$DATA/chv"
log="$DATA/logs/scale_jobs.txt"; echo "== $(date) SCALE=$SCALE PHASE=${PHASE:-} $(git rev-parse --short HEAD)" >> "$log"
sub() {  # name, sbatch args...: submit, log, print the id
  local name=$1; shift; local id
  id=$(sbatch --parsable "${EXCLUDE[@]}" -J "chv${SCALE}-$name" "$@") || return
  [[ "$id" =~ ^[0-9]+$ ]] || { echo "Invalid sbatch job id: $id" >&2; return 1; }
  echo "$name $id" >> "$log"
  { echo "$name $id" >&2; } 2>/dev/null || true; echo "$id"; }
after() { [ -n "$1" ] && echo "--dependency=afterok:$1" || true; }
reached() {  # step: true when the step is START_AT or comes after it
  local s; for s in "${steps[@]}"; do [ "$s" = "${START_AT:-${steps[0]}}" ] && break; [ "$s" = "$1" ] && return 1; done; return 0; }

case "${PHASE:?set PHASE=warmstart|main|writer|audit}" in
warmstart)
  steps=(smoke wsdata sft pilot train profile)
  [ -f "$DATA/chv/splits.json" ] || { echo "run chv/ice/prepare_data.sh and check splits.json first (README step 2)"; exit 1; }
  dep=""
  reached smoke   && dep=$(sub smoke chv/ice/smoke.sbatch)
  reached wsdata  && dep=$(sub wsdata $(after "$dep") chv/ice/warmstart_data.sbatch)
  reached sft     && dep=$(sub sft $(after "$dep") "${SFT_RES[@]}" chv/ice/sft.sbatch)
  reached pilot   && dep=$(STAGE=pilot sub bank-pilot $(after "$dep") -t 06:00:00 chv/ice/banks.sbatch)
  reached train   && dep=$(STAGE=train sub bank-train $(after "$dep") "${BANK_RES[@]}" chv/ice/banks.sbatch)
  # Throughput profile: 5 updates of the full CHV configuration in a throwaway run (PLAN.md Sec. 3).
  reached profile && MODE=chv SEED=17 UPDATES=5 TAG=_profile sub profile $(after "$dep") "${WRITER_RES[@]}" \
      chv/ice/train_writer.sbatch >/dev/null ;;
main)
  steps=(banks writers dev)
  [ -f "$DATA/chv/runs/writer_chv_s17_profile/update_5/adapter_model.safetensors" ] || { echo "profile run missing"; exit 1; }
  [ -f "$DATA/chv/scale_go.txt" ] || { echo "write \$DATA/chv/scale_go.txt after the profile check (README step 4)"; exit 1; }
  dev_bank=""; audit_bank=""
  if reached banks; then
    dev_bank=$(STAGE=dev sub bank-dev "${BANK_RES[@]}" chv/ice/banks.sbatch)
    audit_bank=$(STAGE=audit sub bank-audit "${BANK_RES[@]}" chv/ice/banks.sbatch)
  fi
  finals=(); dep=()
  if reached writers; then
    [ -n "$audit_bank" ] && dep=(--dependency=afterany:$dev_bank:$audit_bank)   # keep two jobs at a time
    for pair in "chv 17 chv 29" "chv 43 likelihood 17" "likelihood 29 likelihood 43" "same_question 17 trajectory 17"; do
      set -- $pair; ends=()
      for run in "$1 $2" "$3 $4"; do
        set -- $run; u=100; case $1 in same_question|trajectory) u=50 ;; esac
        prev=""
        for i in $(seq 1 "$WRITER_LINKS"); do
          d=(${dep[@]+"${dep[@]}"}); [ -n "$prev" ] && d=(--dependency=afterany:$prev)
          prev=$(MODE=$1 SEED=$2 UPDATES=$u sub "writer-$1-$2-$i" ${d[@]+"${d[@]}"} "${WRITER_RES[@]}" chv/ice/train_writer.sbatch)
        done
        ends+=("$prev"); finals+=("$prev")
      done
      dep=(--dependency=afterany:${ends[0]}:${ends[1]})
    done
  fi
  if reached dev; then
    d=(); [ ${#finals[@]} -gt 0 ] && d=(--dependency=afterok:$(IFS=:; echo "${finals[*]}"))
    [ -n "$dev_bank" ] && [ ${#finals[@]} -eq 0 ] && d=(--dependency=afterok:$dev_bank)
    e=$(SPLIT=dev REQUIRE_ALL=1 sub eval-dev ${d[@]+"${d[@]}"} "${EVAL_RES[@]}" chv/ice/eval_ha.sbatch)
    c=$(SCOPE=span sub controls --dependency=afterok:$e "${EVAL_RES[@]}" chv/ice/controls.sbatch)
    m=$(sub masked --dependency=afterok:$c "${EVAL_RES[@]}" chv/ice/post_audit_masked.sbatch)
    sub power --dependency=afterok:$m chv/ice/post_audit_power.sbatch >/dev/null
  fi ;;
writer)  # more links for one unfinished run (resumes from its checkpoint): MODE=<mode> SEED=<seed> PHASE=writer
  u=100; case "${MODE:?set MODE}" in same_question|trajectory) u=50 ;; esac
  prev=""
  for i in $(seq 1 "$WRITER_LINKS"); do
    d=(); [ -n "$prev" ] && d=(--dependency=afterany:$prev)
    prev=$(MODE=$MODE SEED=${SEED:?set SEED} UPDATES=$u sub "writer-$MODE-$SEED-r$i" ${d[@]+"${d[@]}"} "${WRITER_RES[@]}" \
        chv/ice/train_writer.sbatch)
  done ;;
audit)
  [ -f "$DATA/chv/scale_audit_go.txt" ] || { echo "commit the dev results first, then write \$DATA/chv/scale_audit_go.txt (README step 7)"; exit 1; }
  sub audit "${EVAL_RES[@]}" chv/ice/scale_audit.sbatch >/dev/null ;;
*) echo "unknown PHASE=$PHASE"; exit 1 ;;
esac
echo "submitted; see $log" >&2
