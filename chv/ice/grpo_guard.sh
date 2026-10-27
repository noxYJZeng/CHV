# Run guard for chv/ice/grpo_seed.sbatch (sourced; tested by tests_chv/test_grpo_guard.py).
#   grpo_guard <run dir> <n gpus> <total steps> <file with this job's arguments and content fingerprints>
# Returns 0 to start or resume, 3 when the run already finished, 1 when the job must not train.
#
# Configuration: the first job stores its file as <run dir>/config.txt; a later job whose arguments or fingerprints
# (training parquet, initial model, code) differ is refused. ALLOW_CODE_CHANGE=1 exempts only the code fingerprint;
# the new code hash is then appended to <run dir>/code_history.txt.
#
# Checkpoints: latest_checkpointed_iteration.txt is the authority. verl writes it after every rank's files and the
# data cursor are saved, so a step directory above it is an interrupted save (renamed *.partial.<job>, never
# loaded or deleted). The job stops instead of training when the tracker is missing while step directories exist,
# when the tracked step is incomplete, or when steps were logged but no checkpoint exists. The newest complete
# checkpoint below the tracked one is kept as a fallback; older ones are removed. step_log.jsonl lines above the
# tracked step (steps that will be recomputed) move to step_log.discarded.<job>.jsonl.
_grpo_complete() {  # <global_step dir> <n gpus>
  local d=$1 n=$2 r k
  for r in $(seq 0 $((n - 1))); do for k in model optim extra_state; do
    [ -s "$d/actor/${k}_world_size_${n}_rank_${r}.pt" ] || return 1
  done; done
  [ -s "$d/data.pt" ]
}

_grpo_steps() {  # step numbers of the non-partial step directories in <ckpt dir>, ascending
  local d
  for d in "$1"/global_step_*; do
    case "$d" in (*.partial.*) ;; (*) [ -d "$d" ] && echo "${d##*global_step_}" ;; esac
  done | sort -n
}

_grpo_config_ok() {  # <stored> <new>
  if [ "${ALLOW_CODE_CHANGE:-0}" = 1 ]; then
    diff <(/usr/bin/grep -v '^#fp code_sha=' "$1") <(/usr/bin/grep -v '^#fp code_sha=' "$2") > /dev/null
  else
    diff "$1" "$2" > /dev/null
  fi
}

grpo_guard() {
  local rd=$1 n=$2 total=$3 args=$4 ck=$1/checkpoints tag=${SLURM_JOB_ID:-local} s t prev logged
  mkdir -p "$rd"
  if [ -f "$rd/config.txt" ]; then
    if ! _grpo_config_ok "$rd/config.txt" "$args"; then
      echo "REFUSED: arguments or content fingerprints differ from $rd/config.txt:"; diff "$rd/config.txt" "$args"
      return 1
    fi
    if ! diff "$rd/config.txt" "$args" > /dev/null; then
      echo "code changed (ALLOW_CODE_CHANGE=1): $(/usr/bin/grep '^#fp code_sha=' "$args")"
      echo "$tag $(/usr/bin/grep '^#fp code_sha=' "$args")" >> "$rd/code_history.txt"
    fi
  else
    cp "$args" "$rd/config.txt"
  fi
  logged=0; [ -s "$rd/step_log.jsonl" ] && logged=1
  if [ -z "$(_grpo_steps "$ck" 2>/dev/null)" ]; then
    if [ "$logged" = 1 ]; then echo "STOPPED: steps were logged but no checkpoint exists in $ck"; return 1; fi
    echo "starting $rd from scratch"; return 0
  fi
  if [ ! -s "$ck/latest_checkpointed_iteration.txt" ]; then
    echo "STOPPED: step directories exist but $ck/latest_checkpointed_iteration.txt is missing"; return 1
  fi
  t=$(tr -d '[:space:]' < "$ck/latest_checkpointed_iteration.txt")
  case "$t" in (''|*[!0-9]*) echo "STOPPED: tracker is not a step number: '$t'"; return 1 ;; esac
  if [ ! -d "$ck/global_step_$t" ] || ! _grpo_complete "$ck/global_step_$t" "$n"; then
    echo "STOPPED: tracked checkpoint $ck/global_step_$t is missing or incomplete"; return 1
  fi
  prev=""
  for s in $(_grpo_steps "$ck"); do
    if [ "$s" -gt "$t" ]; then
      echo "interrupted save $ck/global_step_$s -> .partial.$tag"; mv "$ck/global_step_$s" "$ck/global_step_$s.partial.$tag"
    elif [ "$s" -lt "$t" ]; then
      if _grpo_complete "$ck/global_step_$s" "$n"; then
        [ -n "$prev" ] && rm -rf "$ck/global_step_$prev"
        prev=$s
      else
        mv "$ck/global_step_$s" "$ck/global_step_$s.partial.$tag"
      fi
    fi
  done
  if [ "$logged" = 1 ]; then
    "${PY_CHV:-python3}" - "$rd/step_log.jsonl" "$t" "$rd/step_log.discarded.$tag.jsonl" <<'PY'
import json, sys
path, t, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
lines = [l for l in open(path) if l.strip()]
keep = [l for l in lines if json.loads(l)["step"] <= t]
drop = [l for l in lines if json.loads(l)["step"] > t]
if drop:
    open(out, "a").writelines(drop)
    open(path, "w").writelines(keep)
    print(f"step log: {len(drop)} line(s) above step {t} moved to {out}")
PY
  fi
  if [ "$t" -ge "$total" ]; then echo "already finished: $t/$total"; return 3; fi
  echo "resuming at $t/$total${prev:+ (fallback checkpoint $prev kept)}"; return 0
}
