"""Full Search-R1 test evaluation as in SEED (arXiv 2607.14777, Sec. 4.1 and Table 3; repo examples/seed_trainer):
every record of the seven test sets (51,713), sampled decoding at temperature 0.4 (val_kwargs do_sample=True),
at most 4 actions, top-3 E5 retrieval, history length 4, prompts left-truncated to 4096 tokens. The metric is
EM per test set and their unweighted macro average; token F1 is co-reported.

  python -m chv.scripts.eval_full --test_parquet $DATA/searchR1/test.parquet --model $PI0 [--lora .../actor] \
      --search_url $SEARCH_URL --out eval/full/pi0

Request seeds are per question (``seed + 16 * row``), so a result does not depend on batching. Questions are run in
chunks; every finished question is appended to ``records.jsonl`` (actions, responses, answer, EM, F1) and a restart
skips them. ``report.json`` is written only once every test record has a result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List

from chv.stage2.evaluation import macro_em, make_test_panels

TEMPERATURE, SEED, SEED_STRIDE, CHUNK = 0.4, 20_261_027, 16, 4096


def question_rows(test_parquet: str) -> List[Dict]:
    panels = make_test_panels(test_parquet, per_source=None)
    rows = [q for src in sorted(panels) for q in panels[src]]
    ids = [r["qid"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("test qids are not unique")
    return rows


def summarize(rows: List[Dict], recs: Dict[str, Dict]) -> Dict:
    missing = [r["qid"] for r in rows if r["qid"] not in recs]
    if missing:
        raise ValueError(f"{len(missing)} test records have no result")
    em: Dict[str, Dict[str, float]] = {}
    f1: Dict[str, Dict[str, float]] = {}
    for r in rows:
        x = recs[r["qid"]]
        em.setdefault(r["data_source"], {})[r["qid"]] = x["em"]
        f1.setdefault(r["data_source"], {})[r["qid"]] = x["f1"]
    turns = [recs[r["qid"]]["turns"] for r in rows]
    return {"macro_em": macro_em(em), "macro_f1": macro_em(f1),
            "em": {s: 100.0 * sum(v.values()) / len(v) for s, v in em.items()},
            "f1": {s: 100.0 * sum(v.values()) / len(v) for s, v in f1.items()},
            "n": {s: len(v) for s, v in em.items()}, "n_total": len(rows), "mean_turns": sum(turns) / len(turns),
            "search_count_share": {k: sum(recs[r["qid"]]["n_search"] == k for r in rows) / len(rows) for k in range(5)},
            "per_question": em, "per_question_f1": f1}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_parquet", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--search_url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only: first N rows per test set")
    args = ap.parse_args()

    from chv.fork import final_answer
    from chv.policy_vllm import VLLMPolicy
    from chv.returns import f1_score
    from chv.search_episode import EnvFactory, Question, new_episode, run_episodes

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = question_rows(args.test_parquet)
    if args.limit:
        rows = [r for src in sorted({r["data_source"] for r in rows})
                for r in [x for x in rows if x["data_source"] == src][:args.limit]]
    seed_of = {r["qid"]: SEED + SEED_STRIDE * i for i, r in enumerate(rows)}
    meta = {"test_parquet_sha256": hashlib.sha256(Path(args.test_parquet).read_bytes()).hexdigest(),
            "model": args.model, "lora": args.lora, "temperature": TEMPERATURE, "seed": SEED, "n_rows": len(rows),
            "limit": args.limit}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    rec_path = out / "records.jsonl"
    recs = {}
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            d = json.loads(line)
            recs[d["qid"]] = d
    todo = [r for r in rows if r["qid"] not in recs]
    print(f"{len(rows)} test records, {len(recs)} done, {len(todo)} to run", flush=True)

    policy = VLLMPolicy(args.model, enable_lora=args.lora is not None)

    class View:
        def generate(self, prompts, n=1, temperature=TEMPERATURE, seed=None, seeds=None):
            return policy.generate(prompts, n=n, temperature=TEMPERATURE, seeds=seeds, lora_path=args.lora)

    env = EnvFactory(args.search_url)
    for c in range(0, len(todo), CHUNK):
        t0 = time.time()
        chunk = todo[c:c + CHUNK]
        eps = run_episodes([new_episode(Question(**q)) for q in chunk], View(), env, temperature=TEMPERATURE,
                           seeds=[seed_of[q["qid"]] for q in chunk])
        with rec_path.open("a") as f:
            for ep in eps:
                gt = ep.q.ground_truth
                golds = list(gt["target"] if isinstance(gt, dict) else gt)
                ans = final_answer(ep)
                d = {"qid": ep.q.qid, "data_source": ep.q.data_source, "em": float(ep.reward or 0.0),
                     "f1": f1_score(ans, golds), "answer": ans, "turns": len(ep.turns),
                     "n_search": sum(t.action.startswith("<search>") for t in ep.turns),
                     "actions": [t.action for t in ep.turns], "responses": [t.response for t in ep.turns],
                     "valid": [t.valid for t in ep.turns], "seed": seed_of[ep.q.qid]}
                recs[d["qid"]] = d
                f.write(json.dumps(d) + "\n")
        print(json.dumps({"done": len(recs), "of": len(rows), "chunk_s": round(time.time() - t0, 1),
                          "prompt_truncated": policy.truncated}), flush=True)
    rep = summarize(rows, recs)
    rep["meta"] = meta
    rep["prompt_truncated"] = policy.truncated
    (out / "report.json").write_text(json.dumps(rep))
    print(json.dumps({k: rep[k] for k in ("macro_em", "macro_f1", "em", "n", "mean_turns")}, indent=1))


if __name__ == "__main__":
    main()
