# Helpers sourced by GPU jobs (after config.sh). Each job runs its own retriever so that no job depends on a
# separate 16 h retriever job. The E5 flat index is loaded in fp16 (~33 GB) on one GPU of the job, but moving it
# there needs another ~32 GB of temporary memory, which fails on an 80 GB H100: use H200 for retriever jobs. Start it
# BEFORE vLLM, which sizes itself from the free memory (CHV_VLLM_GPU_UTIL).
mkdir -p "$DATA/logs"
RETRIEVER_PID=""
ANNOTATOR_PID=""
_chv_cleanup() {
  [ -n "$RETRIEVER_PID" ] && kill "$RETRIEVER_PID" 2>/dev/null
  [ -n "$ANNOTATOR_PID" ] && kill "$ANNOTATOR_PID" 2>/dev/null
  return 0
}
trap _chv_cleanup EXIT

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
  CUDA_VISIBLE_DEVICES=$gpu "$(dirname "$PY_CHV")/vllm" serve "$model" --port "$port" --max-model-len 16384 \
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
