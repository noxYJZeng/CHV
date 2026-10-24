"""Amendment 7 of chv/CF_PLAN.md: a cost-sensitive answer/search router with the frozen grpo_s17 executor.

  python -m chv.scripts.cf_7 splits   --splits splits_cf_1b.json --splits_v2 splits_v2.json --questions .. --out splits_cf_7.json
  python -m chv.scripts.cf_7 measure  --splits splits_cf_7.json --questions .. --model $PI0 --runs runs --out eval/cf_7
  python -m chv.scripts.cf_7 features --splits splits_cf_7.json --questions .. --heldout eval/cf_l0_confirm/c_pi0.jsonl \
      --model $PI0 --runs runs --out eval/cf_7
  python -m chv.scripts.cf_7 fit      --out eval/cf_7 --eval eval --heldout eval/cf_l0_confirm/c_pi0.jsonl

splits: three new pools carved from the train pool of splits_cf_1b.json (Group-1-drawn questions excluded, each
removed from train): cf_route_train (1000 NQ + 1000 HotpotQA, seed 2030), cf_route_calib (500 + 500, seed 2031),
cf_route_confirm (1000 + 1000, seed 2032). None was seen by any trained Actor.
measure: frozen grpo_s17 executor, 6 type-forced repetitions per type at the L0 state of every question in the
three pools (seed per pool). Each pool's file is skipped when it exists.
features: hidden states of the frozen executor (pi_0 + grpo_s17 LoRA) at the decision position (L0 prompt + "<"),
layers 14 / 21 / 28, for the three pools and the Amendment 6 held-out sample.
fit: CV choice of (layer, lambda) on cf_route_train, tau on cf_route_calib, then the frozen router is written
(with its sha256) BEFORE the confirmation values are read; the dev check (Amendment 6 sample) and the one
confirmation analysis follow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EXECUTOR_RUN = "cf1b_grpo_s17"
POOLS = {"cf_route_train": (1000, 2030), "cf_route_calib": (500, 2031), "cf_route_confirm": (1000, 2032)}
MEASURE_SEED = {"cf_route_train": 710_000, "cf_route_calib": 720_000, "cf_route_confirm": 730_000}
REPS = 6
LAYERS = (14, 21, 28)
POP6 = {"answer": 47, "search": 371, "near_tie": 582}


def _splits(args):
    from chv.scripts.build_bank import load_pool
    from chv.splits_cf import make_l0_confirm, stage2_drawn

    if Path(args.out).exists():
        print("exists", args.out)
        return
    _, v2_train, qs = load_pool(args.splits_v2, args.questions, "train")
    sp = json.loads(Path(args.splits).read_text())
    src = {k: q.data_source for k, q in qs.items()}
    drawn = stage2_drawn([q.qid for q in v2_train])
    for name, (n, seed) in POOLS.items():
        sp = make_l0_confirm(sp, src, drawn, per_source=n, seed=seed, name=name)
    used = [set(v) for k, v in sp["pools"].items() if k != "train"]
    assert sum(len(u) for u in used) == len(set().union(*used)), "pools overlap"
    Path(args.out).write_text(json.dumps(sp))
    print({k: len(sp["pools"][k]) for k in POOLS})


def _executor(args) -> str:
    return str(Path(args.runs, EXECUTOR_RUN, "final", "actor"))


def _measure(args):
    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.build_bank import load_pool
    from chv.scripts.cf_1a import PolicyView
    from chv.scripts.cf_1b import adapter_sha256
    from chv.search_episode import EnvFactory, new_episode
    from chv.type_value import measure_types, type_values

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lora = _executor(args)
    engine = VLLMPolicy(args.model, enable_lora=True)
    env = EnvFactory(args.search_url)
    for name in POOLS:
        f = out / f"values_{name}.jsonl"
        if f.exists():
            continue
        _, pool, _ = load_pool(args.splits, args.questions, name)
        m = measure_types([new_episode(q) for q in pool], PolicyView(engine, lora), env, REPS, 1.0, MEASURE_SEED[name])
        recs = []
        for q, x in zip(pool, m):
            v, e = type_values(x, "f1"), type_values(x, "em")
            recs.append({"qid": q.qid, "data_source": q.data_source, "pool": name,
                         "V_answer": v["answer"], "V_search": v["search"], "EM_answer": e["answer"],
                         "EM_search": e["search"],
                         "reps_f1": {t: [s["f1"] for s in x[t] if s["type_ok"]] for t in x},
                         "reps_em": {t: [s["em"] for s in x[t] if s["type_ok"]] for t in x},
                         "steps": {t: float(np.mean([s["steps"] for s in x[t]])) for t in x},
                         "type_ok": {t: sum(s["type_ok"] for s in x[t]) for t in x}})
        f.write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(name, len(recs), flush=True)
    (out / "executor_meta.json").write_text(json.dumps(
        {"lora": lora, "lora_ids": {str(k): v for k, v in engine._lora_paths.items()},
         "adapter_sha256": adapter_sha256(lora)}, indent=1))


def _features(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from chv.scripts.build_bank import load_pool
    from chv.search_episode import Episode, build_prompt
    from chv.tokens import POLICY_MAX_PROMPT_TOKENS, chat_prompt_ids

    out = Path(args.out)
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, _executor(args)).eval()
    lt = tok("<", add_special_tokens=False)["input_ids"]
    assert len(lt) == 1
    sets = {}
    for name in POOLS:
        _, pool, _ = load_pool(args.splits, args.questions, name)
        sets[name] = [(q.qid, build_prompt(q.question, [])) for q in pool]
    a6 = json.loads(Path(args.a6_states).read_text())
    held = {json.loads(l)["qid"]: json.loads(l) for l in Path(args.heldout).read_text().splitlines()}
    sets["a6_dev"] = []
    for q in sorted(a6):
        ep = Episode.from_dict(held[q]["state"])
        sets["a6_dev"].append((q, build_prompt(ep.q.question, ep.turns)))
    for name, items in sets.items():
        f = out / f"features_{name}.npz"
        if f.exists():
            continue
        feats = {l: [] for l in LAYERS}
        with torch.no_grad():
            for i in range(0, len(items), 16):
                seqs = [chat_prompt_ids(tok, p, None)[-POLICY_MAX_PROMPT_TOKENS:] + lt for _, p in items[i:i + 16]]
                L = max(map(len, seqs))
                ids = torch.full((len(seqs), L), tok.pad_token_id or 0, dtype=torch.long, device="cuda")
                att = torch.zeros_like(ids)
                for j, s in enumerate(seqs):
                    ids[j, :len(s)] = torch.tensor(s, device="cuda")
                    att[j, :len(s)] = 1
                hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
                last = torch.tensor([len(s) - 1 for s in seqs], device="cuda")
                for l in LAYERS:
                    feats[l].append(hs[l][torch.arange(len(seqs), device="cuda"), last].float().cpu().numpy())
        np.savez(f, qids=np.array([q for q, _ in items]), **{f"L{l}": np.concatenate(feats[l]) for l in LAYERS})
        print(name, len(items), flush=True)


def _load_values(out: Path, name: str):
    rows = [json.loads(l) for l in (out / f"values_{name}.jsonl").read_text().splitlines()]
    return {r["qid"]: r for r in rows}


def _feat(out: Path, name: str):
    z = np.load(out / f"features_{name}.npz")
    return list(z["qids"]), {f"L{l}": z[f"L{l}"] for l in LAYERS}


def _aligned(out, name, metric="f1"):
    """qids with finite D, features per layer, D."""
    vals = _load_values(out, name)
    qids, F = _feat(out, name)
    ka, ks = ("V_answer", "V_search") if metric == "f1" else ("EM_answer", "EM_search")
    D = np.array([vals[q][ka] - vals[q][ks] for q in qids], float)
    keep = np.isfinite(D)
    return [q for q, k in zip(qids, keep) if k], {l: X[keep] for l, X in F.items()}, D[keep], vals


def _fit(args):
    from chv.cf_7_route import (boot_gain, boot_gain_strat, choose_tau, cv_select, decision, fit_logistic, route,
                                scores, split_half_router, standardize, gain)

    out = Path(args.out)
    rep = {}
    # 1. router training: CV choice of (layer, lambda), then the final fit on all training states
    qt, Ft, Dt, _ = _aligned(out, "cf_route_train")
    cv = cv_select(Ft, Dt)
    Xt, mu, sd = standardize(Ft[cv["layer"]])
    theta = fit_logistic(Xt, Dt, cv["lambda"])
    rep["train"] = {"n": len(Dt), "cv_logloss": cv["cv_logloss"], "layer": cv["layer"], "lambda": cv["lambda"],
                    "share_D_pos": float(np.mean(Dt > 0)), "share_D_neg": float(np.mean(Dt < 0)),
                    "oof_gain_tau_0.5": gain(cv["oof_scores"] > 0.5, Dt)}
    # 2. tau on the calibration pool
    qc, Fc, Dc, _ = _aligned(out, "cf_route_calib")
    pc = scores(theta, standardize(Fc[cv["layer"]], mu, sd)[0])
    tau = choose_tau(pc, Dc)
    rep["calib"] = {"n": len(Dc), **tau, "gain_at_tau": boot_gain(route(pc, tau["tau"]), Dc),
                    "gain_tau_0.5": boot_gain(pc > 0.5, Dc)}
    # 3. freeze the router before any confirmation value is read
    router = {"layer": cv["layer"], "lambda": cv["lambda"], "tau": tau["tau"], "theta": theta.tolist(),
              "mu": mu.tolist(), "sd": sd.tolist()}
    blob = json.dumps(router, sort_keys=True).encode()
    (out / "router.json").write_bytes(blob)
    rep["router_sha256"] = hashlib.sha256(blob).hexdigest()
    print("router frozen", rep["router_sha256"][:16], "layer", cv["layer"], "lambda", cv["lambda"], "tau", tau["tau"],
          flush=True)

    def apply(F):
        return scores(theta, standardize(F[cv["layer"]], mu, sd)[0])

    # 4. dev check on the Amendment 6 held-out sample (opened data; V of the same frozen executor, seed 700000)
    a6 = json.loads(Path(args.a6_states).read_text())
    v6 = {json.loads(l)["qid"]: json.loads(l) for l in Path(args.a6_exec).read_text().splitlines()}
    q6, F6 = _feat(out, "a6_dev")
    D6 = np.array([v6[q]["V_answer"] - v6[q]["V_search"] for q in q6], float)
    k6 = np.isfinite(D6)
    st6 = np.array([a6[q] for q in q6])[k6]
    p6 = apply({l: X[k6] for l, X in F6.items()})
    D6 = D6[k6]
    rep["dev_a6"] = {"router": boot_gain_strat(route(p6, tau["tau"]), D6, st6, POP6),
                     "tau_0.5": boot_gain_strat(p6 > 0.5, D6, st6, POP6),
                     "label": boot_gain_strat(st6 == "answer", D6, st6, POP6),
                     "always_answer": boot_gain_strat(np.ones(len(D6), bool), D6, st6, POP6)}
    # 5. the one confirmation analysis
    rep["confirm"] = {}
    for metric in ("f1", "em"):
        qf, Ff, Df, vals = _aligned(out, "cf_route_confirm", metric)
        pf = apply(Ff)
        ra = route(pf, tau["tau"])
        src = np.array([vals[q]["data_source"] for q in qf])
        r = {"gain": boot_gain(ra, Df), "tau_0.5": boot_gain(pf > 0.5, Df),
             "always_answer": boot_gain(np.ones(len(Df), bool), Df),
             "by_source": {s: boot_gain(ra[src == s], Df[src == s]) for s in sorted(set(src))}}
        key = "reps_f1" if metric == "f1" else "reps_em"
        da, db = split_half_router([vals[q][key]["answer"] for q in qf], [vals[q][key]["search"] for q in qf])
        m = np.isfinite(da) & np.isfinite(db)
        r["split_half_label_reference"] = {**boot_gain(da[m] > 0, db[m]),
                                           "router_on_same_half": boot_gain(ra[m], db[m])}
        va, vs = (np.array([vals[q][k] for q in qf]) for k in (("V_answer", "V_search") if metric == "f1"
                                                              else ("EM_answer", "EM_search")))
        r["levels"] = {"always_search": float(vs.mean()), "router": float(np.where(ra, va, vs).mean()),
                       "always_answer": float(va.mean())}
        st = {t: np.array([vals[q]["steps"][t] for q in qf]) for t in ("answer", "search")}
        r["turns"] = {"always_search": float(st["search"].mean()),
                      "router": float(np.where(ra, st["answer"], st["search"]).mean())}
        rep["confirm"][metric] = r
    rep["decision"] = decision(rep["confirm"]["f1"])
    rep["executor"] = json.loads((out / "executor_meta.json").read_text())
    rep["type_ok"] = {n: {t: sum(r["type_ok"][t] for r in _load_values(out, n).values()) for t in ("answer", "search")}
                      for n in POOLS}
    (out / "analysis.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["decision"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("splits", "measure", "features", "fit"))
    for a in ("splits", "splits_v2", "questions", "model", "runs", "out", "heldout", "a6_states", "a6_exec"):
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    args = ap.parse_args()
    {"splits": _splits, "measure": _measure, "features": _features, "fit": _fit}[args.cmd](args)


if __name__ == "__main__":
    main()
