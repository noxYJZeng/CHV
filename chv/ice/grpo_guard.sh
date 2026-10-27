# Run guard for chv/ice/grpo_seed.sbatch (sourced; tested by tests_chv/test_grpo_guard.py).
#   grpo_guard <run dir> <n gpus> <total steps> <file with this job's training arguments, one per line>
# Returns 0 to start or resume, 3 when the run already finished, 1 when the job is refused.
#   - The first job stores its arguments as <run dir>/config.txt; a later job with different arguments is refused.
#   - A checkpoint is complete when every rank's model / optim / extra_state file and data.pt are non-empty. An
#     incomplete one is renamed *.partial.<job> (kept for inspection, never loaded); older complete ones are removed
#     and latest_checkpointed_iteration.txt is rewritten to the newest complete step.
_grpo_complete() {  # <global_step dir> <n gpus>
  local d=$1 n=$2 r k
  for r in $(seq 0 $((n - 1))); do for k in model optim extra_state; do
    [ -s "$d/actor/${k}_world_size_${n}_rank_${r}.pt" ] || return 1
  done; done
  [ -s "$d/data.pt" ]
}

grpo_guard() {
  local rd=$1 n=$2 total=$3 args=$4 ck=$1/checkpoints d last tag=${SLURM_JOB_ID:-local}
  mkdir -p "$rd"
  if [ -f "$rd/config.txt" ]; then
    if ! diff "$rd/config.txt" "$args" > /dev/null; then
      echo "REFUSED: training arguments differ from $rd/config.txt:"; diff "$rd/config.txt" "$args"; return 1
    fi
  else
    cp "$args" "$rd/config.txt"
  fi
  [ -d "$ck" ] || { echo "starting $rd from scratch"; return 0; }
  for d in "$ck"/global_step_*; do
    [ -d "$d" ] || continue
    case "$d" in *.partial.*) continue ;; esac
    _grpo_complete "$d" "$n" || { echo "incomplete checkpoint $d -> $d.partial.$tag"; mv "$d" "$d.partial.$tag"; }
  done
  last=$(for d in "$ck"/global_step_*; do case "$d" in (*.partial.*) ;; (*) [ -d "$d" ] && echo "${d##*global_step_}" ;; esac; done | sort -n | tail -1)
  if [ -z "$last" ]; then rm -f "$ck/latest_checkpointed_iteration.txt"; echo "no complete checkpoint in $ck; starting from scratch"; return 0; fi
  echo "$last" > "$ck/latest_checkpointed_iteration.txt"
  for d in "$ck"/global_step_*; do
    case "$d" in *.partial.*) ;; "$ck/global_step_$last") ;; *) rm -rf "$d" ;; esac
  done
  if [ "$last" -ge "$total" ]; then echo "already finished: $last/$total"; return 3; fi
  echo "resuming at $last/$total"; return 0
}
