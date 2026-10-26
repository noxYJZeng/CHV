"""X1 of chv/WRITER_PLAN.md (frozen 2026-10-25): exploratory single-seed writer trial on development data.

  python -m chv.scripts.x1 states   --splits splits_v2.json --questions .. --model $PI0 --runs runs --out eval/x1
  python -m chv.scripts.x1 bank     --model $PI0 --runs runs --out eval/x1
  python -m chv.scripts.x1 inputs   --w0 eval/w0 --out eval/x1                 (CPU)
  python -m chv.scripts.x1 annotate --model $PI0 --out eval/x1                 (OPENAI_* = the local Qwen3-8B)
  python -m chv.scripts.x1 sft      --model $PI0 --out eval/x1                 (S0)
  python -m chv.scripts.x1 grpo     --model $PI0 --runs runs --out eval/x1     (CHV)
  python -m chv.scripts.x1 sftc     --model $PI0 --out eval/x1                 (SFT-continue)
  python -m chv.scripts.x1 advise   --model $PI0 --out eval/x1                 (greedy development advice)
  python -m chv.scripts.x1 execute  --model $PI0 --runs runs --w0 eval/w0 --out eval/x1
  python -m chv.scripts.x1 analyze  --w0 eval/w0 --out eval/x1

Every step resumes from its output files. The executor adapter is only ever loaded into vLLM; its sha256 is checked
at the start and the end of every GPU step. Wall time per step goes to cost.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from chv import x1
from chv.scripts.w0 import EXEC_SEED, EXECUTOR_RUN, L1_TRIES, N_EXEC, TEMPERATURE

EXECUTOR_SHA = "6dbe154bac76f136c3462d7135dd629f516787bb74e3368d687ee8314721e47d"
POOL, PER_SOURCE = "v2_writer_train", 500
STATE_SEED, BANK_SEED = 830_000, 840_000
K, R = 8, 8
LORA_R, LORA_ALPHA = 16, 32
SFT_LR, SFT_EPOCHS, GRPO_LR, KL_COEF, GRAD_CLIP, MICRO = 1e-4, 2, 2e-5, 0.01, 1.0, 4
WRITER_SEED = 17
ARMS_W = ("s0", "chv", "sftc")
DEV_LIMIT = None  # all development states

if os.environ.get("X1_SMOKE"):  # engineering check only: tiny sizes, separate output directory
    PER_SOURCE, DEV_LIMIT = 4, 6
    x1.UPDATES, x1.STATES_PER_UPDATE = 2, 4


def _executor(args) -> str:
    return str(Path(args.runs, EXECUTOR_RUN, "final", "actor"))


def _check_executor(args):
    from chv.scripts.cf_1b import adapter_sha256

    sha = adapter_sha256(_executor(args))
    if sha != EXECUTOR_SHA:
        raise RuntimeError(f"executor adapter changed: {sha}")
    return sha


@contextmanager
def _phase(args, name: str, gpus: int = 1, gpu: bool = True):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if gpu and getattr(args, "runs", None):
        _check_executor(args)
    t0 = time.time()
    yield
    if gpu and getattr(args, "runs", None):
        _check_executor(args)
    w = time.time() - t0
    with (out / "cost.jsonl").open("a") as f:
        f.write(json.dumps({"phase": name, "wall_s": w, "gpus": gpus if gpu else 0,
                            "gpu_h": w * gpus / 3600 if gpu else 0.0, "job": os.environ.get("SLURM_JOB_ID")}) + "\n")


def _jl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def _wl(path: Path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, path)


def _engine(args, util=None):
    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.cf_1a import PolicyView

    engine = VLLMPolicy(args.model, enable_lora=True, gpu_memory_utilization=util)
    assert engine._lora_id(_executor(args), None) == 1_000_000  # executor first: the same LoRA id as in W0
    return engine, PolicyView(engine, _executor(args))


# ----------------------------------------------------------------------------------------------- data
def _states(args):
    from chv.scripts.build_bank import load_pool
    from chv.search_episode import EnvFactory, new_episode, prefix, run_episodes

    out = Path(args.out)
    f = out / "train_states.jsonl"
    if f.exists():
        return
    with _phase(args, "train_states"):
        _, pool, _ = load_pool(args.splits, args.questions, POOL)
        qs = []
        for src in sorted({q.data_source for q in pool}):
            qs += [q for q in pool if q.data_source == src][:PER_SOURCE]
        _, pol = _engine(args)
        env = EnvFactory(args.search_url)
        found, pending = {}, list(range(len(qs)))
        for attempt in range(L1_TRIES):
            eps = run_episodes([new_episode(qs[i]) for i in pending], pol, env, temperature=TEMPERATURE,
                               seed=STATE_SEED + 1_000 * attempt)
            still = []
            for i, ep in zip(pending, eps):
                if len(ep.turns) > 1 and ep.turns[0].action.startswith("<search>"):
                    found[i] = prefix(ep, 1)
                else:
                    still.append(i)
            pending = still
            if not pending:
                break
        (out / "train_unavailable.json").write_text(json.dumps([{"qid": qs[i].qid, "data_source": qs[i].data_source}
                                                                for i in pending]))
        _wl(f, [{"qid": qs[i].qid, "data_source": qs[i].data_source, "state": found[i].to_dict()} for i in sorted(found)])
    print("train states", len(found), "unavailable", len(pending), flush=True)


def _bank(args):
    from chv.fork import build_forks
    from chv.returns import f1_score
    from chv.search_episode import EnvFactory, Episode
    from chv.type_value import golds

    out = Path(args.out)
    f = out / "train_bank.jsonl"
    if f.exists():
        return
    with _phase(args, "train_bank"):
        rows = _jl(out / "train_states.jsonl")
        eps = [Episode.from_dict(r["state"]) for r in rows]
        _, pol = _engine(args)
        forks = build_forks(eps, [len(e.turns) for e in eps], pol, EnvFactory(args.search_url), K, R, BANK_SEED,
                            outcome_R=0, temperature=TEMPERATURE)
        recs = []
        for r, ep, fk in zip(rows, eps, forks):
            g = golds(ep)
            recs.append({"qid": r["qid"], "data_source": r["data_source"], "prompt": fk.prompt, "siblings": [
                {"response": s.response, "action": s.action, "em_A": s.returns,
                 "f1_A": [f1_score(a, g) for a in s.answers[:R]], "answers": s.answers, "env_steps": s.env_steps}
                for s in fk.siblings]})
        _wl(f, recs)
    print("train bank", len(recs), flush=True)


def _input_rows(states, bank):
    from chv.search_episode import Episode
    from chv.type_value import golds

    rows = []
    for s in states:
        ep = Episode.from_dict(s["state"])
        b = bank[s["qid"]]
        sib = b["siblings"]
        cands = list(golds(ep)) + [a for x in sib for a in x["answers"] if a]
        t = x1.a_table([x["action"] for x in sib], [x["f1_A"][:R] for x in sib], cands, b["prompt"])
        rows.append({"qid": s["qid"], "data_source": s["data_source"], "visible": b["prompt"], "candidates": cands,
                     "table": t["rows"], "n_invalid": t["n_invalid"],
                     "writer_prompt": x1.writer_prompt(ep.q.question, s["state"]["turns"], t["rows"])})
    return rows


def _inputs(args):
    out = Path(args.out)
    for split, sdir, sf, bf in (("train", out, "train_states.jsonl", "train_bank.jsonl"),
                                ("dev", Path(args.w0), "states.jsonl", "bank.jsonl")):
        f = out / f"inputs_{split}.jsonl"
        if f.exists():
            continue
        bank = {r["qid"]: r for r in _jl(sdir / bf)}
        st = _jl(sdir / sf)
        _wl(f, _input_rows(st if split == "train" else st[:DEV_LIMIT], bank))
        print("inputs", split, flush=True)


def _ntok(tok):
    return lambda s: len(tok(s, add_special_tokens=False)["input_ids"])


def _annotate(args):
    from concurrent.futures import ThreadPoolExecutor

    from transformers import AutoTokenizer

    from chv.scripts.build_sft_data import openai_annotator

    out = Path(args.out)
    f = out / "targets.jsonl"
    if f.exists():
        return
    with _phase(args, "annotate_8b", gpu=True):
        inp = _jl(out / "inputs_train.jsonl")
        tok = AutoTokenizer.from_pretrained(args.model)
        call = openai_annotator(os.environ["OPENAI_BASE_URL"], os.environ.get("OPENAI_API_KEY", "EMPTY"),
                                os.environ["OPENAI_MODEL"], no_thinking=True)

        def one(r):
            try:
                raw, err = call(r["writer_prompt"]), None
            except Exception as e:  # counted, not retried
                raw, err = "", str(e)
            c = x1.check_advice(raw, _ntok(tok), r["candidates"], r["visible"])
            return {"qid": r["qid"], "raw": raw, "error": err, **c}

        with ThreadPoolExecutor(max_workers=16) as pool:
            recs = list(pool.map(one, inp))
        _wl(f, recs)
        st = {k: sum(r["status"] == k for r in recs) for k in ("ok", "parse", "long", "leak")}
        st["errors"] = sum(bool(r["error"]) for r in recs)
        (out / "targets_stats.json").write_text(json.dumps({"n": len(recs), **st, "model": os.environ["OPENAI_MODEL"]}))
    print("targets", st, flush=True)


# ----------------------------------------------------------------------------------------------- training
def _load_writer(args, adapter=None, trainable=True):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    if trainable:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    if adapter is None:
        model = get_peft_model(base, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                                                target_modules="all-linear", task_type="CAUSAL_LM"))
    else:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model, tok


def _end_id(tok):
    return tok.convert_tokens_to_ids("<|im_end|>")


def _target_ids(tok, advice: str):
    return tok(json.dumps({"advice": advice}, ensure_ascii=False), add_special_tokens=False)["input_ids"] + [_end_id(tok)]


def _prompt_ids(tok, text):
    from chv.tokens import WRITER_MAX_PROMPT_TOKENS, chat_prompt_ids

    return chat_prompt_ids(tok, text, WRITER_MAX_PROMPT_TOKENS)


def _sft_updates(model, tok, opt, batches, log_path: Path, tag: str):
    """One optimizer step per batch of (prompt ids, target ids); loss = mean over examples of token NLL."""
    import torch

    from chv.logprobs import response_logprobs

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    params = [p for p in model.parameters() if p.requires_grad]
    for u, batch in enumerate(batches):
        t0 = time.time()
        loss_sum = 0.0
        if batch:
            model.train()
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(batch), MICRO):
                ch = batch[i:i + MICRO]
                lps = response_logprobs(model, [p for p, _ in ch], [t for _, t in ch], pad)
                loss = sum(-lp.mean() for lp in lps) / len(batch)
                loss.backward()
                loss_sum += float(loss.item())
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            opt.step()
            model.eval()
        with log_path.open("a") as f:
            f.write(json.dumps({"phase": tag, "update": u, "n": len(batch), "loss": loss_sum,
                                "seconds": time.time() - t0}) + "\n")


def _targets(out: Path):
    return {r["qid"]: r["advice"] for r in _jl(out / "targets.jsonl") if r["status"] == "ok"}


def _sft(args):
    import torch

    out = Path(args.out)
    d = out / "writers" / "s0"
    if (d / "adapter_config.json").exists():
        return
    with _phase(args, "sft_s0"):
        torch.manual_seed(WRITER_SEED)
        inp = {r["qid"]: r for r in _jl(out / "inputs_train.jsonl")}
        tg = _targets(out)
        model, tok = _load_writer(args)
        ex = [(_prompt_ids(tok, inp[q]["writer_prompt"]), _target_ids(tok, a)) for q, a in sorted(tg.items())]
        order = x1.sft_permutations(len(ex), SFT_EPOCHS, WRITER_SEED)
        per = x1.STATES_PER_UPDATE
        batches = [[ex[i] for i in order[j:j + per]] for j in range(0, len(order), per)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SFT_LR)
        _sft_updates(model, tok, opt, batches, out / "train_log.jsonl", "s0")
        model.save_pretrained(str(d))
    print("S0 updates", len(batches), "examples", len(ex), flush=True)


def _sftc(args):
    import torch

    out = Path(args.out)
    d = out / "writers" / "sftc"
    if (d / "adapter_config.json").exists():
        return
    with _phase(args, "sftc"):
        torch.manual_seed(WRITER_SEED)
        inp = _jl(out / "inputs_train.jsonl")
        tg = _targets(out)
        model, tok = _load_writer(args, str(out / "writers" / "s0"))
        sched = x1.schedule(len(inp), x1.UPDATES, x1.STATES_PER_UPDATE, WRITER_SEED)
        batches = [[(_prompt_ids(tok, inp[i]["writer_prompt"]), _target_ids(tok, tg[inp[i]["qid"]]))
                    for i in b if inp[i]["qid"] in tg] for b in sched]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SFT_LR)
        _sft_updates(model, tok, opt, batches, out / "train_log.jsonl", "sftc")
        model.save_pretrained(str(d))
    print("SFT-continue updates", len(batches), "examples", sum(map(len, batches)), flush=True)


def _execute_advice(engine, pol, env, states, advices, seeds):
    """First action with the advice as teacher prompt (request seed = base), then continue without guidance
    (request s at base + s). One record per (state, advice, base seed)."""
    from chv.fork import final_answer
    from chv.returns import f1_score
    from chv.scorer import skill_prompt
    from chv.search_episode import build_prompt, prefix, run_episodes
    from chv.type_value import action_type, golds

    prompts = [skill_prompt(build_prompt(s.q.question, s.turns), a) for s, a in zip(states, advices)]
    resp = [o[0] for o in engine.generate(prompts, n=1, temperature=TEMPERATURE, lora_path=pol.lora, seeds=seeds)]
    eps = run_episodes([prefix(s, len(s.turns)) for s in states], pol, env, forced_first=list(resp),
                       temperature=TEMPERATURE, seeds=list(seeds))
    return [{"response": r, "type": action_type(r), "f1": f1_score(final_answer(ep), golds(ep)),
             "em": float(ep.reward or 0.0), "steps": len(ep.turns) - len(s.turns)}
            for r, ep, s in zip(resp, eps, states)]


def _grpo(args):
    import torch

    from chv.checkpoint import load_checkpoint, save_checkpoint
    from chv.logprobs import response_logprobs
    from chv.reward import group_advantages
    from chv.search_episode import EnvFactory, Episode
    from chv.tokens import WRITER_MAX_PROMPT_TOKENS

    out = Path(args.out)
    run = out / "writers" / "chv_run"
    final = out / "writers" / "chv"
    if (final / "adapter_config.json").exists():
        return
    with _phase(args, "grpo_chv"):
        torch.manual_seed(WRITER_SEED)
        inp = _jl(out / "inputs_train.jsonl")
        states = {r["qid"]: Episode.from_dict(r["state"]) for r in _jl(out / "train_states.jsonl")}
        sched = x1.schedule(len(inp), x1.UPDATES, x1.STATES_PER_UPDATE, WRITER_SEED)
        s0 = str(out / "writers" / "s0")
        model, tok = _load_writer(args, s0)
        ref, _ = _load_writer(args, s0, trainable=False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=GRPO_LR)
        run.mkdir(parents=True, exist_ok=True)
        st = load_checkpoint(str(run), model, "default", opt)
        start = st["next_update"] if st else 0
        engine, pol = _engine(args, util=float(os.environ.get("CHV_VLLM_GPU_UTIL", "0.40")))
        env = EnvFactory(args.search_url)
        ntok, pad = _ntok(tok), (tok.pad_token_id if tok.pad_token_id is not None else 0)
        sync_dir = run / "sync"
        for u in range(start, x1.UPDATES):
            t0 = time.time()
            path = sync_dir / f"u{u}"
            model.save_pretrained(str(path))
            batch = [inp[i] for i in sched[u]]
            gens = engine.generate([r["writer_prompt"] for r in batch], n=x1.M, temperature=1.0,
                                   seed=WRITER_SEED * 1_000 + u, lora_path=str(path), max_tokens=x1.MAX_NEW_TOKENS,
                                   max_prompt_tokens=WRITER_MAX_PROMPT_TOKENS, return_ids=True)
            checks = [[x1.check_advice(g["text"], ntok, r["candidates"], r["visible"]) for g in row]
                      for r, row in zip(batch, gens)]
            jobs, keys = [], []  # one execution per (slot, distinct valid advice, e)
            for b, (r, row) in enumerate(zip(batch, checks)):
                for a in sorted({c["advice"] for c in row if c["advice"]}):
                    for e in range(x1.E):
                        jobs.append((states[r["qid"]], a, x1.exec_seed(u, b, e)))
                        keys.append((b, a, e))
            res = _execute_advice(engine, pol, env, [j[0] for j in jobs], [j[1] for j in jobs], [j[2] for j in jobs])
            by = {}
            for k, x in zip(keys, res):
                by.setdefault(k[:2], [None] * x1.E)[k[2]] = x
            items, glog = [], []
            for b, (r, row, ch) in enumerate(zip(batch, gens, checks)):
                rewards = [float(np.mean([x["f1"] for x in by[(b, c["advice"])]])) if c["advice"] else 0.0 for c in ch]
                adv = group_advantages(rewards)
                glog.append({"qid": r["qid"], "status": [c["status"] for c in ch], "advice": [c.get("advice") for c in ch],
                             "rewards": rewards, "exec_f1": [[x["f1"] for x in by[(b, c["advice"])]] if c["advice"]
                                                             else None for c in ch],
                             "exec_type": [[x["type"] for x in by[(b, c["advice"])]] if c["advice"] else None for c in ch],
                             "n_distinct_valid": len({c["advice"] for c in ch if c["advice"]}),
                             "reward_var": float(np.var(rewards)), "zero_adv": bool(np.allclose(adv, 0))})
                p_ids = _prompt_ids(tok, r["writer_prompt"])
                for g, a in zip(row, adv):
                    if abs(a) > 1e-8 and g["ids"]:
                        items.append((p_ids, g["ids"], float(a)))
            loss, kl_sum = 0.0, 0.0
            if items:
                model.train()
                opt.zero_grad(set_to_none=True)
                for i in range(0, len(items), MICRO):
                    ch = items[i:i + MICRO]
                    lps = response_logprobs(model, [p for p, _, _ in ch], [c for _, c, _ in ch], pad)
                    with torch.no_grad():
                        rps = response_logprobs(ref, [p for p, _, _ in ch], [c for _, c, _ in ch], pad)
                    l = 0.0
                    for (_, _, a), lp, rp in zip(ch, lps, rps):
                        diff = rp - lp
                        kl = (torch.exp(diff) - diff - 1).mean()
                        l = l + (-a * lp.mean() + KL_COEF * kl) / len(items)
                        kl_sum += float(kl.item())
                    l.backward()
                    loss += float(l.item())
                torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                opt.step()
                model.eval()
            shutil.rmtree(path, ignore_errors=True)
            stat = [s for g in glog for s in g["status"]]
            rec = {"phase": "chv", "update": u, "loss": loss, "kl_mean": kl_sum / max(1, len(items)),
                   "n_items": len(items), "n_exec": len(jobs), "seconds": time.time() - t0,
                   "reward_mean": float(np.mean([x for g in glog for x in g["rewards"]])),
                   "zero_adv_share": float(np.mean([g["zero_adv"] for g in glog])),
                   "reward_var_mean": float(np.mean([g["reward_var"] for g in glog])),
                   "status": {k: stat.count(k) for k in ("ok", "parse", "long", "leak")},
                   "duplicates": sum(sum(c == "ok" for c in g["status"]) - g["n_distinct_valid"] for g in glog)}
            with (out / "train_log.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            with (run / "groups.jsonl").open("a") as f:
                f.write("".join(json.dumps({"update": u, **g}) + "\n" for g in glog))
            print(json.dumps({k: rec[k] for k in ("update", "reward_mean", "zero_adv_share", "n_exec", "seconds")}),
                  flush=True)
            if (u + 1) % 5 == 0 or u + 1 == x1.UPDATES:
                save_checkpoint(str(run), model, "default", opt, {"next_update": u + 1})
        model.save_pretrained(str(final))


# ----------------------------------------------------------------------------------------------- development
def _writer_dir(out: Path, arm: str) -> Path:
    return out / "writers" / arm


def _advise(args):
    from transformers import AutoTokenizer

    from chv.policy_vllm import VLLMPolicy
    from chv.tokens import WRITER_MAX_PROMPT_TOKENS

    out = Path(args.out)
    todo = [a for a in ARMS_W if not (out / f"advice_{a}.jsonl").exists()]
    if not todo:
        return
    with _phase(args, "advise_dev", gpu=True):
        inp = _jl(out / "inputs_dev.jsonl")
        tok = AutoTokenizer.from_pretrained(args.model)
        engine = VLLMPolicy(args.model, enable_lora=True)
        for arm in todo:
            outs = engine.generate([r["writer_prompt"] for r in inp], n=1, temperature=0.0,
                                   lora_path=str(_writer_dir(out, arm)), max_tokens=x1.MAX_NEW_TOKENS,
                                   max_prompt_tokens=WRITER_MAX_PROMPT_TOKENS)
            recs = [{"qid": r["qid"], "raw": o[0], **x1.check_advice(o[0], _ntok(tok), r["candidates"], r["visible"])}
                    for r, o in zip(inp, outs)]
            for x in recs:
                x["n_tokens"] = _ntok(tok)(x["advice"]) if x["advice"] else None
            _wl(out / f"advice_{arm}.jsonl", recs)
            print("advice", arm, {k: sum(x["status"] == k for x in recs) for k in ("ok", "parse", "long", "leak")},
                  flush=True)


def _execute(args):
    """W0's execution scheme exactly: jobs = states x N_EXEC in W0's order, first action seed EXEC_SEED (request
    seed EXEC_SEED * 1_000_003 + job index), continuation via continue_with(seed EXEC_SEED + 2)."""
    from chv.scorer import skill_prompt
    from chv.search_episode import EnvFactory, Episode, build_prompt
    from chv.type_value import action_type, continue_with

    out = Path(args.out)
    todo = [a for a in ARMS_W if not (out / f"exec_{a}.jsonl").exists()]
    if not todo:
        return
    with _phase(args, "execute_dev"):
        rows = _jl(Path(args.w0) / "states.jsonl")[:DEV_LIMIT]
        eps = [Episode.from_dict(r["state"]) for r in rows]
        _, pol = _engine(args)
        env = EnvFactory(args.search_url)
        from agent_system.environments.env_package.search.projection import search_projection

        from chv.scripts.w0_replay import raw_query

        for arm in todo:
            adv = {r["qid"]: r["advice"] for r in _jl(out / f"advice_{arm}.jsonl")}
            prompts = []
            for r, ep in zip(rows, eps):
                p = build_prompt(ep.q.question, ep.turns)
                a = adv[r["qid"]]
                prompts.append(skill_prompt(p, a) if a else p)
            jobs = [i for i in range(len(eps)) for _ in range(N_EXEC)]
            resp = [o[0] for o in pol.generate([prompts[i] for i in jobs], n=1, temperature=TEMPERATURE, seed=EXEC_SEED)]
            rets = continue_with([eps[i] for i in jobs], resp, pol, env, TEMPERATURE, EXEC_SEED + 2)
            per = [[] for _ in eps]
            for i, rp, x in zip(jobs, resp, rets):
                act = search_projection([rp])[0][0]
                per[i].append({"type": action_type(rp), "f1": x["f1"], "em": x["em"], "steps": x["steps"],
                               "response": rp, "action": act, "query": raw_query(act)})
            _wl(out / f"exec_{arm}.jsonl", [{"qid": r["qid"], "execs": p} for r, p in zip(rows, per)])
            print("exec", arm, flush=True)


def _analyze(args):
    from chv.w0 import query_of

    out, w0 = Path(args.out), Path(args.w0)
    srows = _jl(w0 / "state_rows.jsonl")[:DEV_LIMIT]
    built = json.loads((w0 / "guidance.json").read_text())["built"][:DEV_LIMIT]
    bank = {r["qid"]: r for r in _jl(w0 / "bank.jsonl")}
    inp = {r["qid"]: r for r in _jl(out / "inputs_dev.jsonl")}
    ex = {a: {r["qid"]: r["execs"] for r in _jl(w0 / f"exec_{a}.jsonl")} for a in ("none", "dtext")}
    ex.update({a: {r["qid"]: r["execs"] for r in _jl(out / f"exec_{a}.jsonl")} for a in ARMS_W})
    adv = {a: {r["qid"]: r for r in _jl(out / f"advice_{a}.jsonl")} for a in ARMS_W}
    rows = []
    for s, d in zip(srows, built):
        q = s["qid"]
        r = {"qid": q, "best_type": d["best_type"], "f1_dact": s["f1_dact"], "em_dact": s["em_dact"]}
        for a in x1.ARMS:
            for m in ("f1", "em"):
                r[f"{m}_{a}"] = float(np.mean([e[m] for e in ex[a][q]]))
        r["target"] = (query_of(bank[q]["siblings"][d["best"]]["action"])
                       if d["best_type"] == "search" and d["source"] == "template" else None)
        rows.append(r)
    rep = x1.analyze(rows)
    diag = {}
    for a in x1.ARMS:
        es = [e for r in rows for e in ex[a][r["qid"]]]
        dg = {"search_share": float(np.mean([e["type"] == "search" for e in es])),
              "answer_share": float(np.mean([e["type"] == "answer" for e in es]))}
        if a in ARMS_W:
            tq = [(e, r["target"]) for r in rows if r["target"] for e in ex[a][r["qid"]]]
            nq = lambda x: x1.norm_query(x) if x else None
            dg["target_match_all"] = float(np.mean([nq(e["query"]) == nq(t) for e, t in tq]))
            srch = [(e, t) for e, t in tq if e["type"] == "search"]
            dg["target_match_search"] = float(np.mean([nq(e["query"]) == nq(t) for e, t in srch])) if srch else None
            tab = [(e, {x1.norm_query(x["query"]) for x in inp[r["qid"]]["table"] if x["query"]})
                   for r in rows for e in ex[a][r["qid"]] if e["type"] == "search"]
            dg["search_query_in_table"] = float(np.mean([nq(e["query"]) in t for e, t in tab])) if tab else None
            st = [adv[a][r["qid"]]["status"] for r in rows]
            dg["advice_status"] = {k: st.count(k) for k in ("ok", "parse", "long", "leak")}
            dg["fallback_share"] = float(np.mean([x != "ok" for x in st]))
            nt = [adv[a][r["qid"]]["n_tokens"] for r in rows if adv[a][r["qid"]]["advice"]]
            dg["advice_tokens_mean_ok"] = float(np.mean(nt)) if nt else None
        diag[a] = dg
    rep["diagnostics"] = diag
    cost = _jl(out / "cost.jsonl") if (out / "cost.jsonl").exists() else []
    rep["cost"] = {"phases": cost, "gpu_h_total": float(sum(c["gpu_h"] for c in cost))}
    rep["targets_stats"] = json.loads((out / "targets_stats.json").read_text())
    (out / "analysis.json").write_text(json.dumps(rep, indent=1))
    _wl(out / "state_rows.jsonl", rows)
    print(json.dumps(rep["decision"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("states", "bank", "inputs", "annotate", "sft", "grpo", "sftc", "advise", "execute",
                                    "analyze"))
    for a in ("splits", "questions", "model", "runs", "out", "w0"):
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    args = ap.parse_args()
    {"states": _states, "bank": _bank, "inputs": _inputs, "annotate": _annotate, "sft": _sft, "grpo": _grpo,
     "sftc": _sftc, "advise": _advise, "execute": _execute, "analyze": _analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
