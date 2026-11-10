#!/usr/bin/env bash
# Copy the outputs of a model-scale extension from $DATA into results/scale_<scale>/ (the layout of the 1.7B
# results/), for committing. Run from the repository root on the ICE login node after each phase:
#   SCALE=4b STEP=warmstart bash chv/ice/collect_scale.sh   # warm start, pilot + train banks, profile, budget check
#   SCALE=4b STEP=dev       bash chv/ice/collect_scale.sh   # dev + audit banks, writer logs, dev analyses, power
#   SCALE=4b STEP=audit     bash chv/ice/collect_scale.sh   # the audit evaluation, audit return gaps
# Every step also refreshes compute/jobs.tsv (Slurm accounting of every submitted job). Weights stay in $DATA.
set -euo pipefail
cd "$(dirname "$0")/../.."
source chv/ice/scale.sh
source chv/ice/config.sh
O=results/scale_$SCALE; C="$DATA/chv"; E="$C/eval"
mkdir -p "$O/compute"
copy() {  # src dst: copy a file or the files of a directory (no subdirectories)
  if [ -d "$1" ]; then mkdir -p "$2"; /usr/bin/find "$1" -maxdepth 1 -type f -exec cp -p {} "$2/" \;
  else mkdir -p "$(dirname "$2")"; cp -p "$1" "$2"; fi; }
runs() {  # config, log and input hashes of writer runs
  local r; for r in "$C"/runs/writer_*; do
    [ -d "$r" ] || continue
    mkdir -p "$O/writer_runs/$(basename "$r")"
    for f in config.json log.jsonl inputs.sha256; do [ -f "$r/$f" ] && cp -p "$r/$f" "$O/writer_runs/$(basename "$r")/"; done
  done; return 0; }
case "${STEP:?set STEP=warmstart|dev|audit}" in
  warmstart)
    copy "$C/sft" "$O/warmstart"
    [ -d "$DATA/models/logs/sft" ] && copy "$DATA/models/logs/sft" "$O/warmstart/sft_logs"
    for f in splits.json; do copy "$C/$f" "$O/banks/$f"; done
    for f in pilot.jsonl pilot.exclusions.json r_choice.json train.jsonl train.exclusions.json train_episodes.jsonl; do
      [ -f "$C/banks/$f" ] && copy "$C/banks/$f" "$O/banks/$f"; done
    runs
    "$PY_CHV" -m chv.scripts.scale_profile --scale "$SCALE" --data "$DATA" --out "$O/profile/profile.json" ;;
  dev)
    for f in dev.jsonl dev.exclusions.json dev_sources.jsonl audit.jsonl audit.exclusions.json audit_sources.jsonl; do
      copy "$C/banks/$f" "$O/banks/$f"; done
    runs
    copy "$E/dev" "$O/dev"; copy "$E/dev/controls_span" "$O/dev/controls_span"
    copy "$E/stage1_masked" "$O/stage1_completion/masked"; copy "$E/stage1_power" "$O/stage1_completion/power"
    mkdir -p "$O/return_gaps"; for r in f1 em; do
      "$PY_CHV" -m chv.scripts.return_gaps --bank "$O/banks/dev.jsonl" --returns $r --out "$O/return_gaps/return_gaps_dev_$r.json"
    done ;;
  audit)
    [ -f "$E/scale_audit/DONE" ] || { echo "audit not finished"; exit 1; }
    copy "$E/scale_audit" "$O/audit"; copy "$E/scale_audit/primary" "$O/audit/primary"
    copy "$E/scale_audit/controls" "$O/audit/controls"
    mkdir -p "$O/return_gaps"; for r in f1 em; do
      "$PY_CHV" -m chv.scripts.return_gaps --bank "$O/banks/audit.jsonl" --returns $r --out "$O/return_gaps/return_gaps_audit_$r.json"
    done ;;
  *) echo "unknown STEP=$STEP"; exit 1 ;;
esac
ids=$(awk 'NF == 2 && $1 != "==" {print $2}' "$DATA/logs/scale_jobs.txt" | paste -sd, -)
{ printf 'job_id\tname\tstate\telapsed_s\talloc_tres\tstart\n'
  sacct -X -P -n -j "$ids" -o JobID,JobName,State,ElapsedRaw,AllocTRES,Start | tr '|' '\t'; } > "$O/compute/jobs.tsv"
du -sh "$O"; echo "collected into $O; commit it (README)"
