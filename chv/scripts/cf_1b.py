"""Step 1b of chv/CF_PLAN.md: L0 label guidance during Actor training, 4 arms x 3 seeds, 30 updates.

  python -m chv.scripts.cf_1b labels    --splits_v2 .. --splits_l0 splits_cf_l0.json --splits_out splits_cf_1b.json \
                                        --questions .. --model $PI0 --out eval/cf_1b
  python -m chv.scripts.cf_1b calibrate --splits splits_cf_1b.json --questions .. --model $PI0 --out eval/cf_1b
  python -m chv.scripts.cf_1b evaluate  --splits splits_cf_1b.json --questions .. --model $PI0 [--lora L] \
                                        --heldout eval/cf_l0_confirm/c_pi0.jsonl --out eval/cf_1b/<arm>_s<seed>.json
  python -m chv.scripts.cf_1b analyze   --dir eval/cf_1b

labels: pool cf_1b_train (1000 NQ + 1000 HotpotQA from the train pool of splits_cf_l0.json, seed 2029,
Group-1-drawn excluded, removed from train). pi_0 type values at L0 with 6 type-forced repetitions per type
(the A-half protocol of steps 1a / 1a-L0); decisive if |D| >= 0.2. labels_1b.json maps each decisive qid to
its label. Training uses the whole pool; only decisive questions get guidance.

calibrate: lambda* for the signed arms, one rule fixed before training: on 3 collection rounds of pi_0 (pilot
seed 5, no update), median |lambda* x clip(l_guided - l_plain, -1, 1)| over guided tokens = 0.25 x median
|A_ep| over episodes in groups with unequal scores. Correct guidance; the fixed arm uses the same number.

evaluate: no guidance. (a) Held-out: the 1,000 cf_l0_confirm L0 states with their A-half labels; 8
executions each of the evaluated policy (natural next action, then continued). (b) cf_actor_dev, greedy,
EM / F1 per question.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

POOL = "cf_1b_train"
PILOT_SEED = 5
PILOT_ROUNDS = 3
LAMBDA_RULE = 0.25
LABEL_REPS = 6
N_EVAL = 8
EVAL_SEED = 500_000
LABEL_SEED = 400_000


def calibrate_lambda(deltas, ep_adv, ep_scores, ep_groups, rule: float = LAMBDA_RULE) -> dict:
    """lambda* = rule x median |A_ep| (groups with unequal scores) / median |clip(delta, -1, 1)| (guided tokens)."""
    from collections import defaultdict

    by = defaultdict(list)
    for a, s, g in zip(ep_adv, ep_scores, ep_groups):
        by[g].append((a, s))
    a_abs = [abs(a) for m in by.values() if len({s for _, s in m}) > 1 for a, _ in m]
    d_abs = np.abs(np.clip(np.asarray(deltas, float), -1.0, 1.0))
    med_a, med_d = float(np.median(a_abs)), float(np.median(d_abs))
    if not a_abs or med_d <= 0:
        raise ValueError("calibration undefined: no unequal groups or median |delta| = 0")
    return {"lambda": rule * med_a / med_d, "median_abs_adv": med_a, "median_abs_clip_delta": med_d,
            "n_tokens": int(d_abs.size), "n_adv": len(a_abs), "share_delta_clipped": float(np.mean(np.abs(deltas) > 1))}


def _labels(args):
    from chv.scripts.build_bank import load_pool
    from chv.policy_vllm import VLLMPolicy
    from chv.search_episode import EnvFactory, new_episode
    from chv.splits_cf import make_l0_confirm, stage2_drawn
    from chv.type_value import DECISIVE_MIN, type_values, measure_types

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not Path(args.splits_out).exists():
        _, v2_train, qs = load_pool(args.splits_v2, args.questions, "train")
        l0 = json.loads(Path(args.splits_l0).read_text())
        sp = make_l0_confirm(l0, {k: q.data_source for k, q in qs.items()}, stage2_drawn([q.qid for q in v2_train]),
                             per_source=1000, seed=2029, name=POOL)
        Path(args.splits_out).write_text(json.dumps(sp))
    sp = json.loads(Path(args.splits_out).read_text())
    used = {q for k, v in sp["pools"].items() if k not in ("train", POOL) for q in v}
    assert not used & set(sp["pools"][POOL]), "cf_1b_train overlaps an existing pool"
    f = out / "labels_1b.json"
    if f.exists():
        return
    _, pool, _ = load_pool(args.splits_out, args.questions, POOL)
    states = [new_episode(q) for q in pool]
    m = measure_types(states, _view(VLLMPolicy(args.model, enable_lora=True), None), EnvFactory(args.search_url),
                      LABEL_REPS, 1.0, LABEL_SEED + 10_000)
    rows, labels = [], {}
    for q, x in zip(pool, m):
        v = type_values(x)
        d = v["search"] - v["answer"]
        lab = ("search" if d > 0 else "answer") if np.isfinite(d) and abs(d) >= DECISIVE_MIN else None
        if lab:
            labels[q.qid] = lab
        rows.append({"qid": q.qid, "data_source": q.data_source, "D": d, "label": lab,
                     "force_failed": sum(not s["type_ok"] for t in x for s in x[t]), "reps": sum(len(x[t]) for t in x)})
    (out / "labels_1b_measure.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    f.write_text(json.dumps(labels))
    print(json.dumps({"pool": len(pool), "decisive": len(labels),
                      "answer": sum(v == "answer" for v in labels.values())}))


def adapter_sha256(lora):
    """sha256 of the adapter weights file (None for pi_0), recorded with every evaluation."""
    import hashlib

    if not lora:
        return None
    f = Path(lora, "adapter_model.safetensors")
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None


def _view(engine, lora):
    from chv.scripts.cf_1a import PolicyView

    return PolicyView(engine, lora)


def _calibrate(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from chv.scripts.build_bank import load_pool
    from chv.search_episode import EnvFactory
    from chv.stage2.models import PolicyModel, VLLMSamplers
    from chv.stage2.trainer import Stage2Config, Stage2Trainer

    out = Path(args.out)
    if (out / "lambda.json").exists():
        return
    _, questions, _ = load_pool(args.splits, args.questions, POOL)
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"),
                           adapter_name="actor")  # LoRA B = 0: the actor view is pi_0
    pm = PolicyModel(model, tok)
    vs = VLLMSamplers(args.model, None, sync_dir=str(out / "calib_sync"), max_lora_rank=64)
    cfg = Stage2Config(condition="cf_signed", seed=PILOT_SEED, cf_labels=str(out / "labels_1b.json"),
                       cf_guidance="correct", cf_lambda=0.0)
    tr = Stage2Trainer(pm, vs.view, EnvFactory(args.search_url), questions, cfg, str(out / "calib_run"),
                       on_update=vs.sync_actor)
    deltas, adv, scores, groups = [], [], [], []
    for u in range(PILOT_ROUNDS):
        rows, _, _ = tr.collect(u)
        idx = [i for i, r in enumerate(rows) if r.teacher_prompt]
        old = pm.token_logprobs([rows[i].prompt for i in idx], [rows[i].response for i in idx], "actor")
        tea = pm.token_logprobs([rows[i].teacher_prompt for i in idx], [rows[i].response for i in idx], "actor")
        for o, t in zip(old, tea):
            deltas += (t - o).float().cpu().tolist()
        e = tr._last_episodes
        adv += list(e["adv"])
        scores += list(e["scores"])
        groups += [f"{u}|{g}" for g in e["groups"]]
    res = calibrate_lambda(deltas, adv, scores, groups)
    res.update(rule=f"median|lambda*clip(delta)| = {LAMBDA_RULE} x median|A_ep|", pilot_seed=PILOT_SEED,
               rounds=PILOT_ROUNDS)
    (out / "lambda.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def _evaluate(args):
    from chv.fork import final_answer
    from chv.policy_vllm import VLLMPolicy
    from chv.returns import f1_score
    from chv.scripts.build_bank import load_pool
    from chv.search_episode import Episode, EnvFactory, new_episode, run_episodes
    from chv.type_value import measure_guidance

    engine = VLLMPolicy(args.model, enable_lora=True)
    pol = _view(engine, args.lora)
    env = EnvFactory(args.search_url)
    held = [json.loads(l) for l in Path(args.heldout).read_text().splitlines()]
    states = [Episode.from_dict(r["state"]) for r in held]
    res = measure_guidance(states, [None] * len(states), pol, env, N_EVAL, 1.0, EVAL_SEED)
    heldout = [{"qid": r["qid"], "data_source": r["data_source"], "decisive": r["decisive"], "label": r["correct"],
                "match": float(np.mean([x["type"] == r["correct"] for x in xs])) if r["decisive"] else None,
                "search_share": float(np.mean([x["type"] == "search" for x in xs])),
                "f1": float(np.mean([x["f1"] for x in xs])), "em": float(np.mean([x["em"] for x in xs]))}
               for r, xs in zip(held, res)]

    class Greedy:
        def generate(self, prompts, n=1, temperature=0.0, seed=None, **kw):
            return engine.generate(prompts, n=n, temperature=0.0, seed=seed, lora_path=args.lora)

    _, dev, _ = load_pool(args.splits, args.questions, "cf_actor_dev")
    eps = run_episodes([new_episode(q) for q in dev], Greedy(), env, temperature=0.0, seed=0)
    devr = [{"qid": ep.q.qid, "data_source": ep.q.data_source, "em": float(ep.reward or 0.0),
             "f1": f1_score(final_answer(ep), list(ep.q.ground_truth["target"] if isinstance(ep.q.ground_truth, dict)
                                                  else ep.q.ground_truth)), "turns": len(ep.turns)} for ep in eps]
    Path(args.out).write_text(json.dumps({"lora": args.lora, "lora_ids": {str(k): v for k, v in engine._lora_paths.items()},
                                          "adapter_sha256": adapter_sha256(args.lora), "heldout": heldout, "dev": devr}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("labels", "calibrate", "evaluate", "analyze"))
    for a in ("splits_v2", "splits_l0", "splits_out", "splits", "questions", "model", "out", "lora", "heldout", "dir"):
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    args = ap.parse_args()
    if args.cmd == "analyze":
        from chv.cf_1b_analysis import analyze_dir

        rep = analyze_dir(args.dir)
        Path(args.dir, "analysis.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep["decision"], indent=1))
        return
    {"labels": _labels, "calibrate": _calibrate, "evaluate": _evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
