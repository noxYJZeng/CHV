"""Full Search-R1 test evaluation as in SEED (arXiv 2607.14777, Sec. 4.1 and Table 3; repo examples/seed_trainer):
every record of the seven test sets (51,713), sampled decoding at temperature 0.4 (val_kwargs do_sample=True),
at most 4 actions, top-3 E5 retrieval, history length 4, prompts left-truncated to 4096 tokens. The metric is
EM per test set and their unweighted macro average; token F1 is co-reported.

  python -m chv.scripts.eval_full --test_parquet $DATA/searchR1/test.parquet --model $PI0 [--lora .../actor] \
      --search_url $SEARCH_URL --out eval/full/pi0

Request seeds are per question (``seed + 16 * row``), so a result does not depend on batching. Questions are run in
chunks; every finished question is appended to ``records.jsonl`` (actions, responses, answer, EM, F1) and a restart
skips them. ``report.json`` is written only once every test record has a result.

``meta.json`` records content fingerprints: test parquet sha256, model (and LoRA) file hashes, a hash of the
evaluation code, the retriever files (path, size, mtime) and the decoding settings. An existing output directory is
resumed only when all of them match; otherwise, or when records exist without meta.json or name questions outside
the test set, the run is refused, so old records are never mixed into a new result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List

from chv.stage2.evaluation import macro_em, make_test_panels

TEMPERATURE, SEED, SEED_STRIDE, CHUNK = 0.4, 20_261_027, 16, 4096
ROOT = Path(__file__).resolve().parents[2]
EVAL_CODE = ["chv/scripts/eval_full.py", "chv/search_episode.py", "chv/policy_vllm.py", "chv/tokens.py", "chv/fork.py",
             "chv/returns.py", "chv/reward.py", "chv/stage2/evaluation.py", "agent_system/environments/prompts/search.py"]
EVAL_CODE_DIRS = ["agent_system/environments/env_package/search"]
MODEL_FILES = (".json", ".safetensors", ".txt", ".model", ".bin")
# keys that must match for a resume (paths are recorded but may differ)
RESUME_KEYS = ("test_parquet_sha256", "model_sha256", "lora_sha256", "eval_code_sha256", "retriever", "temperature",
               "seed", "seed_stride", "n_rows", "limit")


def _sha_file(path, h=None):
    h = h or hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h


def tree_sha256(d) -> str:
    """Hash of every model file (name and content) in ``d``, in sorted order."""
    h = hashlib.sha256()
    files = sorted(p for p in Path(d).rglob("*") if p.is_file() and p.suffix in MODEL_FILES)
    if not files:
        raise ValueError(f"no model files in {d}")
    for p in files:
        h.update(str(p.relative_to(d)).encode())
        _sha_file(p, h)
    return h.hexdigest()


def eval_code_sha256() -> str:
    h = hashlib.sha256()
    files = [ROOT / f for f in EVAL_CODE] + sorted(p for d in EVAL_CODE_DIRS for p in (ROOT / d).rglob("*.py"))
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode())
        _sha_file(p, h)
    return h.hexdigest()


def retriever_id(searchr1_dir) -> Dict:
    if not searchr1_dir:
        return {}
    out = {}
    for name in ("e5_Flat.index", "wiki-18.jsonl"):
        p = Path(searchr1_dir) / name
        st = p.stat()
        out[name] = {"path": str(p), "size": st.st_size, "mtime": int(st.st_mtime)}
    return out


def check_resume(out: Path, meta: Dict, qids) -> Dict[str, Dict]:
    """Existing records of ``out`` if they may be continued under ``meta``; raises SystemExit otherwise."""
    rec_path, meta_path = out / "records.jsonl", out / "meta.json"
    if not rec_path.exists():
        return {}
    if not meta_path.exists():
        raise SystemExit(f"REFUSED: {rec_path} exists without meta.json")
    old = json.loads(meta_path.read_text())
    diff = {k: (old.get(k), meta.get(k)) for k in RESUME_KEYS if old.get(k) != meta.get(k)}
    if diff:
        raise SystemExit(f"REFUSED: {out} was produced under a different configuration: {diff}")
    recs = {}
    for line in rec_path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            recs[d["qid"]] = d
    stray = set(recs) - set(qids)
    if stray:
        raise SystemExit(f"REFUSED: {len(stray)} records in {rec_path} are not test questions of this run")
    return recs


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
    ap.add_argument("--searchr1_dir", default=os.environ.get("SEARCHR1_DIR"),
                    help="directory of e5_Flat.index / wiki-18.jsonl, recorded in meta.json")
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
    meta = {"test_parquet": args.test_parquet, "test_parquet_sha256": _sha_file(args.test_parquet).hexdigest(),
            "model": args.model, "model_sha256": tree_sha256(args.model), "lora": args.lora,
            "lora_sha256": tree_sha256(args.lora) if args.lora else None, "eval_code_sha256": eval_code_sha256(),
            "retriever": retriever_id(args.searchr1_dir), "temperature": TEMPERATURE, "seed": SEED,
            "seed_stride": SEED_STRIDE, "n_rows": len(rows), "limit": args.limit}
    rec_path = out / "records.jsonl"
    recs = check_resume(out, meta, [r["qid"] for r in rows])
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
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
