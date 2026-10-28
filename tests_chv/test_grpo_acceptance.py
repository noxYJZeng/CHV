import json
import os

import pytest

from chv.scripts import grpo_acceptance as ga

LR = {1: 0.0, 2: 5e-7, 3: 1e-6, 4: 1e-6}
TOTAL = 10


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _steps(steps):
    return [{"step": s, "questions": [f"nq:{s * 1000 + i}" for i in range(128)], "actor/lr": LR[s],
             "actor/grad_norm": 0.5} for s in steps]


def _sync(steps, turns=3, rank=0):
    """One process: per step `turns` syncs; the first sync of step s > first sees the update of step s - 1."""
    recs, call = [], 0
    for k, s in enumerate(steps):
        for t in range(turns):
            call += 1
            changed = None if call == 1 else (TOTAL if t == 0 and LR[steps[k - 1]] > 0 else 0)
            probes = [{"name": n, "shape_equal": True, "max_abs_diff": 0.0,
                       "vllm_changed": None if call == 1 else (changed == TOTAL and "norm" not in n)}
                      for n in ga.REQUIRED_PROBES]
            recs.append({"call": call, "rank": rank, "total": TOTAL, "changed": changed, "probes": probes})
    return recs


def _write_sync(d, procs, ranks=4, mutate=None):
    for r in range(ranks):
        rows = [x for p in procs for x in _sync(p, rank=r)]
        if mutate:
            mutate(r, rows)
        _write(os.path.join(d, "sync", f"sync_rank{r}.jsonl"), rows)


STATE = {"optim_states": 300, "optim_step_min": 4.0, "optim_step_max": 4.0, "exp_avg_sq_first": 1e-9,
         "sched_last_epoch": 2, "lr": 1e-6, "param_sum_first": 3.25, "cuda_rng_sum": 123}


def _ckpt_lines(tag, path, override=None):
    out = []
    for r in range(4):
        d = {"rank": r, "path": path, **STATE, **(override or {})}
        out.append(f"(WorkerDict pid={100 + r}) [{tag}] {json.dumps(d)}")
    return out


def _fixture(tmp_path, load_override=None, b_questions_shift=False, partial=False, refused=True, ranks=4,
             no_probes=False, b_rc=0, merge_ok=True, b_mutate=None):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a / "step_log.jsonl", _steps([1, 2]) + _steps([3, 4]))
    bs = _steps([1, 2, 3, 4])
    if b_questions_shift:
        bs[2]["questions"] = bs[3]["questions"]
    _write(b / "step_log.jsonl", bs)
    def mut_a(r, rows):
        if partial and r == 2:
            rows[-3]["changed"] = TOTAL - 1
        if no_probes:
            for x in rows:
                x["probes"] = []

    _write_sync(str(a), [[1, 2], [3, 4]], ranks=ranks, mutate=mut_a)
    _write_sync(str(b), [[1, 2, 3, 4]], ranks=ranks, mutate=b_mutate)
    p = "/x/checkpoints/global_step_2/actor"
    log = _ckpt_lines("ckpt-save", p) + ["noise"] + _ckpt_lines("ckpt-load", p, load_override)
    (a / "train-1.log").write_text("\n".join(log) + "\n")
    slurm = f"=== a stop=2\n=== a rc=0\n=== a stop=4\n=== a rc=0\n=== b stop=4\n=== b rc={b_rc}\n"
    slurm += "=== guard: changed argument\n=== a stop=6\n"
    slurm += ("REFUSED: arguments differ\n=== a rc=1\n" if refused else "Training Progress\n=== a rc=0\n")
    slurm += f"=== merge\n=== merge rc={0 if merge_ok else 1}\n"
    (tmp_path / "merge_check.json").write_text(json.dumps({"pass": merge_ok, "total": 310, "changed": 200,
                                                           "changed_share": 0.65, "max_rel": 1e-4}))
    _write(str(b / "smoke_eval" / "report.json"), [{"n_total": 21, "macro_em": 30.0}])
    return str(a), str(b), slurm


def test_all_checks_pass(tmp_path):
    rep = ga.analyze(*_fixture(tmp_path))
    assert rep["pass"], {k: v for k, v in rep["checks"].items() if not v["pass"]}


@pytest.mark.parametrize("kw,check", [
    ({"load_override": {"optim_step_max": 0.0}}, "ckpt_restore"),
    ({"load_override": {"lr": 0.0}}, "ckpt_restore"),
    ({"b_questions_shift": True}, "data_cursor"),
    ({"partial": True}, "full_params"),
    ({"refused": False}, "guard_refusal"),
    ({"ranks": 1}, "vllm_sync"),
    ({"ranks": 1}, "full_params"),
    ({"no_probes": True}, "vllm_sync"),
    ({"b_rc": 1}, "run_exit_codes"),
    ({"merge_ok": False}, "merge"),
])
def test_each_failure_is_detected(tmp_path, kw, check):
    rep = ga.analyze(*_fixture(tmp_path, **kw))
    assert not rep["pass"] and not rep["checks"][check]["pass"]


def test_vllm_mismatch_is_detected(tmp_path):
    a, b, slurm = _fixture(tmp_path)
    rows = [json.loads(l) for l in open(os.path.join(b, "sync", "sync_rank3.jsonl"))]
    rows[5]["probes"][0]["max_abs_diff"] = 1e-3
    _write(os.path.join(b, "sync", "sync_rank3.jsonl"), rows)
    assert not ga.analyze(a, b, slurm)["checks"]["vllm_sync"]["pass"]


def test_main_exits_nonzero_on_failure(tmp_path):
    a, b, slurm = _fixture(tmp_path, refused=False)
    log = tmp_path / "slurm.out"
    log.write_text(slurm)
    import subprocess
    import sys

    p = subprocess.run([sys.executable, "-m", "chv.scripts.grpo_acceptance", "--a", a, "--b", b, "--slurm_log",
                        str(log), "--out", str(tmp_path / "rep.json")], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert p.returncode == 1 and json.load(open(tmp_path / "rep.json"))["pass"] is False


def test_sync_check_on_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    from chv import verl_checks as vc

    vc._STATE.update({"call": 0, "prev": None, "prev_vllm": None})
    names = {"model.embed_tokens.weight": (8, 4), "model.norm.weight": (4,),
             **{f"model.layers.{i}.self_attn.{p}_proj.weight": (4, 4) for i in range(2) for p in ("q", "k", "v", "o")},
             **{f"model.layers.{i}.mlp.{p}_proj.weight": (4, 4) for i in range(2) for p in ("gate", "up", "down")}}
    params = {k: torch.randn(*s) for k, s in names.items()}

    class V(torch.nn.Module):
        def __init__(self, p):
            super().__init__()
            self.p = torch.nn.ParameterDict()
            self.load(p)

        def load(self, p):
            m = {"model.embed_tokens.weight": p["model.embed_tokens.weight"], "model.norm.weight": p["model.norm.weight"]}
            for i in range(2):
                m[f"model.layers.{i}.self_attn.qkv_proj.weight"] = torch.cat(
                    [p[f"model.layers.{i}.self_attn.{x}_proj.weight"] for x in ("q", "k", "v")])
                m[f"model.layers.{i}.self_attn.o_proj.weight"] = p[f"model.layers.{i}.self_attn.o_proj.weight"]
                m[f"model.layers.{i}.mlp.gate_up_proj.weight"] = torch.cat(
                    [p[f"model.layers.{i}.mlp.{x}_proj.weight"] for x in ("gate", "up")])
                m[f"model.layers.{i}.mlp.down_proj.weight"] = p[f"model.layers.{i}.mlp.down_proj.weight"]
            self.named = {k: v.to(torch.bfloat16) for k, v in m.items()}

        def named_parameters(self):
            return iter(self.named.items())

    v = V(params)
    r1 = vc.sync_check(params, v, str(tmp_path), 0)
    assert r1["changed"] is None and all(p["max_abs_diff"] == 0.0 for p in r1["probes"])
    assert {p["name"] for p in r1["probes"]} >= {"model.layers.0.self_attn.qkv_proj.weight",
                                                 "model.layers.1.mlp.gate_up_proj.weight"}
    params = {k: t + 0.1 for k, t in params.items()}
    stale = vc.sync_check(params, v, str(tmp_path), 0)  # vLLM not reloaded: mismatch must show
    assert stale["changed"] == len(params) and any(p["max_abs_diff"] > 0 for p in stale["probes"])
    v.load(params)
    r3 = vc.sync_check(params, v, str(tmp_path), 0)
    assert r3["changed"] == 0 and all(p["max_abs_diff"] == 0.0 and p["vllm_changed"] for p in r3["probes"])
    params = dict(params, **{"model.norm.weight": params["model.norm.weight"] + 0.0})
    params = {k: (t if k == "model.norm.weight" else t + 0.1) for k, t in params.items()}
    v.load(params)
    r4 = vc.sync_check(params, v, str(tmp_path), 0)
    assert r4["changed"] == len(params) - 1 and r4["unchanged"] == ["model.norm.weight"]


def _moved(rows):
    return [x for x in rows if x["changed"] not in (None, 0)]


def test_warmup_update_may_leave_a_tensor_unchanged(tmp_path):
    # job 6630471: after the lr-5e-7 update one rank saw 310 of 311 tensors change, all 311 after the next update
    total = 311

    def m2(r, rows):
        for x in rows:
            x["total"] = total
            if x["changed"] == TOTAL:
                x["changed"] = total
        if r == 1:
            _moved(rows)[0]["changed"] = 310
    rep = ga.analyze(*_fixture(tmp_path / "x", b_mutate=m2))
    assert rep["pass"] and rep["checks"]["full_params"]["warmup_partial"][0]["changed"] == 310


@pytest.mark.parametrize("case", ["peak_partial", "warmup_too_few", "warmup_no_later_full", "lr0_changed"])
def test_sync_counts_that_fail(tmp_path, case):
    total = 311

    def m(r, rows):
        for x in rows:
            x["total"] = total
            if x["changed"] == TOTAL:
                x["changed"] = total
        mv = _moved(rows)  # b: updates at lr 5e-7 (step 2) and 1e-6 (step 3)
        if r != 1:
            return
        if case == "peak_partial":
            mv[1]["changed"] = 310
        elif case == "warmup_too_few":
            mv[0]["changed"] = 300
        elif case == "warmup_no_later_full":
            mv[0]["changed"] = 310
            mv[1]["changed"] = 310
        elif case == "lr0_changed":  # the lr-0 update of step 1 must not move anything
            nxt = [x for x in rows if x["call"] > 1 and x["changed"] == 0][0]
            nxt["changed"] = total
    rep = ga.analyze(*_fixture(tmp_path, b_mutate=m))
    assert not rep["pass"] and not rep["checks"]["full_params"]["pass"]
