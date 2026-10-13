#!/usr/bin/env bash
#SBATCH -J chv-diag-state
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Diagnostic (dev only): target-state-conditioned 8B writer, no training.
#   strong        source episode only (existing)
#   state_noexp   target's visible history only (at turn 0 this is the question)
#   state_exp     paired cross-question source episode + target's visible history
#   none          no skill (Delta = 0)
# Plus the shuffled-vs-no-experience/no-skill comparisons. Primary scope: span; all-token supplementary.
# Sensitivity: key comparisons repeated without states where a state-conditioned skill names the gold answer.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; E="$DATA/chv/eval/dev"; D="$E/diag"; S="$D/source"; T="$D/state"; mkdir -p "$T"
W() { "$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --model "$ANNOTATOR_MODEL" --state_bank "$B/dev.jsonl" "$@"; }
W --no_experience --name state_noexp --out "$T/state_noexp.jsonl"
W --name state_exp --out "$T/state_exp.jsonl"
"$PY_CHV" - "$D/strong.jsonl" "$T" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines()]
Path(sys.argv[2], "none.jsonl").write_text("".join(json.dumps({**r, "writer": "none", "skill": "", "raw": ""}) + "\n" for r in rows))
leak = set()
for w in ("state_noexp", "state_exp"):
    for l in Path(sys.argv[2], f"{w}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if r.get("mentions_target_gold"):
            leak.add(r["target_fork_id"])
Path(sys.argv[2], "leak_ids.json").write_text(json.dumps(sorted(leak)))
print({"states_with_gold_mention": len(leak)})
PY
"$PY_CHV" - "$B/dev.jsonl" "$T" <<'PY'
import json, sys
from pathlib import Path
leak = set(json.loads(Path(sys.argv[2], "leak_ids.json").read_text()))
keep = [l for l in Path(sys.argv[1]).read_text().splitlines() if json.loads(l)["fork_id"] not in leak]
Path(sys.argv[2], "dev_noleak.jsonl").write_text("\n".join(keep) + "\n")
print({"states_kept": len(keep)})
PY
skills=("$E/sft.jsonl" "$D/strong.jsonl" "$S/strong_shuffled.jsonl" "$S/noexp_greedy.jsonl" "$S/noexp_sampled.jsonl"
        "$S/fixed_generic.jsonl" "$T/state_noexp.jsonl" "$T/state_exp.jsonl" "$T/none.jsonl")
pairs="state_exp:state_noexp state_noexp:noexp_greedy state_exp:strong state_noexp:none state_exp:none
       strong_shuffled:noexp_greedy strong_shuffled:noexp_sampled strong_shuffled:none strong:none noexp_greedy:none"
for scope in span all; do
  flag=(); [ "$scope" = all ] && flag=(--all_tokens)
  "$PY_CHV" -m chv.scripts.score_skills --bank "$B/dev.jsonl" --skills "${skills[@]}" --scorer "$PI0" "${flag[@]}" \
      --out "$T/deltas_$scope.jsonl"
  for p in $pairs; do
    "$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/dev.jsonl" --deltas "$T/deltas_$scope.jsonl" --chv "${p%%:*}" \
        --baseline "${p##*:}" --returns "$RETURNS" --out "$T/report_${scope}_${p%%:*}_vs_${p##*:}.json"
  done
  for p in state_exp:state_noexp state_noexp:noexp_greedy; do
    "$PY_CHV" -m chv.scripts.analyze_ha --bank "$T/dev_noleak.jsonl" --deltas "$T/deltas_$scope.jsonl" --chv "${p%%:*}" \
        --baseline "${p##*:}" --returns "$RETURNS" --out "$T/noleak_${scope}_${p%%:*}_vs_${p##*:}.json"
  done
done
