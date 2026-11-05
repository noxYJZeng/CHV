# Helpers sourced by GPU jobs (after config.sh). Each job runs its own retriever so that no job depends on a
# separate 16 h retriever job. The E5 flat index is loaded in fp16 (~33 GB) on one GPU of the job, but moving it
# there needs another ~32 GB of temporary memory, which fails on an 80 GB H100: use H200 for retriever jobs. Start it
# BEFORE vLLM, which sizes itself from the free memory (CHV_VLLM_GPU_UTIL).
mkdir -p "$DATA/logs"
RETRIEVER_PID=""
ANNOTATOR_PID=""
CHV_LOCKS=()
_chv_cleanup() {
  [ -n "$RETRIEVER_PID" ] && kill "$RETRIEVER_PID" 2>/dev/null
  [ -n "$ANNOTATOR_PID" ] && kill "$ANNOTATOR_PID" 2>/dev/null
  release_locks
  return 0
}

# Mutual exclusion for an output directory shared by job copies (H100/H200 twins, chain links):
#   run_lock <dir>   -> 0 acquired, 2 held by another running job (the caller exits quietly), 1 undecidable
# <dir>/.lock is created with mkdir (atomic on the shared file system) and holds the owner's job id. A lock whose
# owner is no longer a running job (killed without cleanup) is taken over by renaming it, which only one job can do.
# If Slurm cannot be queried the caller must not proceed. Released by _chv_cleanup on exit.
run_lock() {
  local d=$1/.lock me=${SLURM_JOB_ID:-$$} owner st i
  mkdir -p "$1"
  for i in 1 2 3; do
    if mkdir "$d" 2>/dev/null; then
      echo "$me" > "$d/owner"; CHV_LOCKS+=("$d"); echo "lock $d acquired by job $me"; return 0
    fi
    owner=$(cat "$d/owner" 2>/dev/null)
    [ -n "$owner" ] || { sleep 5; owner=$(cat "$d/owner" 2>/dev/null); }  # holder between mkdir and write
    if [ -n "$owner" ] && [ "$owner" != "$me" ]; then
      if st=$(squeue -h -j "$owner" -o %T 2>&1); then
        case "$st" in
          RUNNING|COMPLETING|CONFIGURING|SUSPENDED|STOPPED|RESIZING|SIGNALING)
            echo "lock $d held by running job $owner"; return 2 ;;
        esac
      elif ! echo "$st" | /usr/bin/grep -qi "invalid job id"; then
        echo "cannot determine the state of lock owner $owner: $st"; return 1
      fi
    fi
    mv "$d" "$d.stale.$me.$i" 2>/dev/null && echo "stale lock of job ${owner:-unknown} taken over by job $me"
  done
  echo "could not acquire $d"; return 1
}

release_locks() {
  local d me=${SLURM_JOB_ID:-$$}
  for d in ${CHV_LOCKS[@]+"${CHV_LOCKS[@]}"}; do
    if [ "$(cat "$d/owner" 2>/dev/null)" = "$me" ]; then rm -f "$d/owner"; rmdir "$d" 2>/dev/null; fi
  done
  CHV_LOCKS=()
}

lock_or_exit() {  # <dir>: exit 0 when another running copy holds it, exit 1 when undecidable
  local rc=0
  run_lock "$1" || rc=$?
  [ "$rc" -eq 0 ] && return 0
  [ "$rc" -eq 2 ] && exit 0
  exit 1
}
trap _chv_cleanup EXIT

count_ckpts() {  # <checkpoint dir>: number of global_step_* dirs; 0 when the dir does not exist yet (set -e safe)
  local n=0 d
  for d in "$1"/global_step_*; do [ -d "$d" ] && n=$((n + 1)); done
  echo "$n"
}

# Scratch quota headroom (ICE: 300 GiB per user; a full quota makes torch.save fail in the middle of a checkpoint,
# job 6622598). need_space <GiB>: exit 1 before any work when less is free or the quota cannot be read.
need_space() {
  local need=$1 fs=${CHV_QUOTA_FS:-/storage/ice1} line used lim i
  [ "${CHV_QUOTA_CHECK:-1}" = 0 ] && return 0
  for i in 1 2 3; do
    line=$(timeout 120 lfs quota -u "$USER" "$fs" 2>/dev/null | awk -v fs="$fs" '$1==fs {print $2, $4}')
    [ -n "$line" ] && break
    sleep 10
  done
  used=$(echo "$line" | cut -d' ' -f1 | tr -dc '0-9'); lim=$(echo "$line" | cut -d' ' -f2 | tr -dc '0-9')
  if [ -z "$used" ] || [ -z "$lim" ] || [ "$lim" -eq 0 ]; then echo "REFUSED: cannot read the quota of $fs"; exit 1; fi
  local free=$(( (lim - used) / 1048576 ))
  if [ "$free" -lt "$need" ]; then echo "REFUSED: $free GiB free on $fs, this job needs $need GiB"; exit 1; fi
  echo "quota: $free GiB free on $fs (need $need)"
}

_wait_http() {  # url, data ('' for GET), pid, log, max_minutes
  local url=$1 data=$2 pid=$3 log=$4 mins=$5
  for _ in $(seq 1 $((mins * 2))); do
    if ! kill -0 "$pid" 2>/dev/null; then echo "process for $url died:"; tail -50 "$log"; return 1; fi
    if [ -n "$data" ]; then
      curl -s -m 60 -X POST "$url" -H 'Content-Type: application/json' -d "$data" | grep -q '"result"' && return 0
    else
      curl -s -m 30 "$url" | grep -q '"data"' && return 0
    fi
    sleep 30
  done
  echo "timeout waiting for $url"; tail -50 "$log"; return 1
}

start_retriever() {  # [gpu index within the job, default 0]; exports SEARCH_URL
  local gpu=${1:-0} port=$((20000 + SLURM_JOB_ID % 20000)) log="$DATA/logs/retriever-$SLURM_JOB_ID.log"
  # chv/retrieval_server.py: SEED's E5 retriever behind one worker thread (GPU faiss is not thread-safe)
  CUDA_VISIBLE_DEVICES=$gpu "$PY_RET" chv/retrieval_server.py \
      --index_path "$SEARCHR1_DIR/e5_Flat.index" --corpus_path "$SEARCHR1_DIR/wiki-18.jsonl" --topk 3 \
      --retriever_name e5 --retriever_model intfloat/e5-base-v2 --faiss_gpu --port "$port" > "$log" 2>&1 &
  RETRIEVER_PID=$!
  export SEARCH_URL="http://127.0.0.1:$port/retrieve"
  _wait_http "$SEARCH_URL" '{"query": "capital of France", "topk": 1}' "$RETRIEVER_PID" "$log" 60 || return 1
  echo "retriever ready at $SEARCH_URL"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
}

start_annotator() {  # model, gpu index, [gpu memory fraction, default 0.9]; exports OPENAI_* for the annotators
  local model=$1 gpu=$2 util=${3:-0.9} port=$((40000 + SLURM_JOB_ID % 20000)) log="$DATA/logs/annotator-$SLURM_JOB_ID.log"
  CUDA_VISIBLE_DEVICES=$gpu "$PY_CHV" "$(dirname "$PY_CHV")/vllm" serve "$model" --port "$port" --max-model-len 16384 \
      --gpu-memory-utilization "$util" > "$log" 2>&1 &
  ANNOTATOR_PID=$!
  export OPENAI_BASE_URL="http://127.0.0.1:$port/v1" OPENAI_MODEL="$model" OPENAI_API_KEY=EMPTY CHV_ANNOTATOR_NO_THINK=1
  _wait_http "$OPENAI_BASE_URL/models" "" "$ANNOTATOR_PID" "$log" 60 || return 1
  echo "annotator ready at $OPENAI_BASE_URL ($model)"
}

stop_annotator() {
  [ -n "$ANNOTATOR_PID" ] && kill "$ANNOTATOR_PID" 2>/dev/null && wait "$ANNOTATOR_PID" 2>/dev/null
  ANNOTATOR_PID=""
  return 0
}

race_twins() {  # copies of one job may be queued under one name on different GPU types; the first to start wins
  local me=$SLURM_JOB_ID j
  for j in $(squeue -u "$USER" -h -n "$SLURM_JOB_NAME" -t RUNNING -o %i); do
    if [ "$j" != "$me" ] && [ "$j" -lt "$me" ]; then echo "twin $j already running; exiting"; exit 0; fi
  done
  for j in $(squeue -u "$USER" -h -n "$SLURM_JOB_NAME" -t PENDING -o %i); do
    if [ "$j" != "$me" ]; then scancel "$j" && echo "cancelled pending twin $j"; fi
  done
}
