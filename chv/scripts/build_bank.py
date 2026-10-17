"""Build a fork bank (and paired source episodes) with the frozen warm start pi_0.

Examples
  # R pilot: 64 pilot states, 8 siblings, 32 continuations (two blocks of up to 16)
  python -m chv.scripts.build_bank --pool pilot --K 8 --R 32 --out banks/pilot.jsonl ...
  # Audit bank: 300 targets, 8 siblings, R continuations + R independent outcome-check continuations
  python -m chv.scripts.build_bank --pool audit_target --K 8 --R 8 --outcome_R 8 --out banks/audit.jsonl ...

One pi_0 episode is sampled per target question; a non-final search decision is chosen with
--select_seed (42). Questions without one are written to the exclusion log. For dev/audit pools the
paired source questions (from splits.json) also get one pi_0 episode each, written to --sources_out.

Second round (--fork_rule layer, v2 pools): each question is assigned a layer (0 = before the first search,
1 = one retrieval result seen, 2 = two or more) and the fork is any decision state of that layer, whatever
pi_0 did there. Unavailable layers are recorded per data source, not re-assigned.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from chv.fork import assign_layers, build_forks, sample_fork_episodes, sample_layer_fork_episodes
from chv.search_episode import EnvFactory, Question, new_episode, run_episodes


def load_pool(splits_path, questions_path, pool):
    splits = json.loads(Path(splits_path).read_text())
    qs = {}
    for line in Path(questions_path).read_text().splitlines():
        d = json.loads(line)
        qs[d["qid"]] = Question(**d)
    return splits, [qs[q] for q in splits["pools"][pool]], qs


def layer_availability(pool, assigned, kept):
    """Per (data source, layer): questions assigned and states found."""
    out = {}
    got = set(kept)
    for i, (q, l) in enumerate(zip(pool, assigned)):
        d = out.setdefault(q.data_source, {}).setdefault(str(l), {"assigned": 0, "found": 0})
        d["assigned"] += 1
        d["found"] += i in got
    return out


def within_pool_pairing(target_qids, qs, seed):
    """v2 pools have no separate source pool: each target is paired with another target question of the same
    data source (a seeded cyclic shift within each source, so nobody is its own source). Source episodes are
    fresh pi_0 episodes of that question, sampled with a separate seed."""
    import random
    from collections import defaultdict

    by = defaultdict(list)
    for q in target_qids:
        by[qs[q].data_source].append(q)
    rng = random.Random(seed)
    pairing = {}
    for s in sorted(by):
        ids = list(by[s])
        rng.shuffle(ids)
        if len(ids) < 2:
            raise ValueError(f"need at least two {s} targets to pair")
        pairing.update({a: b for a, b in zip(ids, ids[1:] + ids[:1])})
    return pairing


def stratified_limit(pool, n, seed):
    """n questions split evenly across data sources (seeded), in pool order.

    The train pool is stored grouped by source, so a plain prefix would take a single source.
    """
    import random
    from collections import defaultdict

    by = defaultdict(list)
    for i, q in enumerate(pool):
        by[q.data_source].append(i)
    srcs = sorted(by)
    rng = random.Random(seed)
    keep = []
    for j, s in enumerate(srcs):
        k = n // len(srcs) + (1 if j < n % len(srcs) else 0)
        keep += rng.sample(by[s], min(k, len(by[s])))
    return [pool[i] for i in sorted(keep)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--questions", required=True, help="questions JSONL from chv.splits --questions_out")
    ap.add_argument("--pool", required=True, choices=["pilot", "train", "dev_target", "audit_target",
                                                      "v2_dev", "v2_confirm", "v2_writer_train", "v2_reserve"])
    ap.add_argument("--limit", type=int, default=None, help="use N questions of the pool, split evenly across data sources")
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--outcome_R", type=int, default=0)
    ap.add_argument("--model", required=True, help="path to the warm-start pi_0")
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")
    ap.add_argument("--select_seed", type=int, default=42)
    ap.add_argument("--max_tries", type=int, default=4, help="re-sample episodes without a fork candidate")
    ap.add_argument("--fork_rule", choices=["search", "layer"], default="search",
                    help="search = v1 (non-final search turns); layer = any decision state of an assigned layer")
    ap.add_argument("--layer_ratios", default="1,1,2", help="--fork_rule layer: parts for layers 0,1,2+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources_out", default=None)
    ap.add_argument("--episodes_out", default=None,
                    help="save the full pi_0 episode of every target question (training source episodes)")
    args = ap.parse_args()

    from chv.policy_vllm import VLLMPolicy

    splits, pool, qs = load_pool(args.splits, args.questions, args.pool)
    if args.limit:
        pool = stratified_limit(pool, args.limit, args.select_seed)
    policy = VLLMPolicy(args.model)
    envs = EnvFactory(args.search_url)

    if args.fork_rule == "layer":
        assigned = assign_layers(pool, tuple(int(x) for x in args.layer_ratios.split(",")), args.select_seed)
        kept, chosen, turns, tries, excluded = sample_layer_fork_episodes(
            pool, assigned, policy, envs, seed=args.seed, select_seed=args.select_seed, max_tries=args.max_tries)
        availability = layer_availability(pool, assigned, kept)
    else:
        chosen, turns, tries, excluded = sample_fork_episodes(pool, policy, envs, seed=args.seed,
                                                              select_seed=args.select_seed, max_tries=args.max_tries)
        availability = None
    if args.episodes_out:  # the episodes the forks come from (training source episodes)
        with open(args.episodes_out, "w") as f:
            for ep in chosen:
                f.write(json.dumps(ep.to_dict()) + "\n")

    forks = build_forks(chosen, turns, policy, envs, K=args.K, R=args.R, seed=args.seed + 10_000,
                        outcome_R=args.outcome_R, layers=args.fork_rule == "layer")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for fk in forks:
            f.write(json.dumps(fk.to_dict()) + "\n")
    with out.with_suffix(".exclusions.json").open("w") as f:
        json.dump({"n_pool": len(pool), "n_forks": len(forks), "max_tries": args.max_tries,
                   "tries_histogram": {k: tries.count(k) for k in sorted(set(tries))}, "excluded": excluded,
                   "fork_rule": args.fork_rule, "layer_availability": availability}, f, indent=1)

    split = args.pool.replace("_target", "")
    pairing = splits.get("pairs", {}).get(split)
    if args.sources_out and pairing is None and args.pool.startswith("v2_"):
        pairing = within_pool_pairing([fk.qid for fk in forks], qs, args.select_seed)
    if args.sources_out and pairing is not None:
        src_qs = [qs[pairing[fk.qid]] for fk in forks]
        src_eps = run_episodes([new_episode(q) for q in src_qs], policy, envs, seed=args.seed + 20_000)
        with open(args.sources_out, "w") as f:
            for fk, ep in zip(forks, src_eps):
                f.write(json.dumps({"target_fork_id": fk.fork_id, "source": ep.to_dict()}) + "\n")
    print(json.dumps({"forks": len(forks), "excluded": len(excluded), "prompts_truncated_to_4096": policy.truncated}))


if __name__ == "__main__":
    main()
