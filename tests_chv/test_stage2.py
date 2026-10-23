import json

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from chv.search_episode import Question  # noqa: E402
from chv.stage2.advantages import grpo_advantages, loo_branch_advantages  # noqa: E402
from chv.stage2.models import PolicyModel  # noqa: E402
from chv.stage2.trainer import Stage2Config, Stage2Trainer  # noqa: E402
from tests_chv.conftest import FakePolicy  # noqa: E402

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"


def _pm(with_writer=False):
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TINY)
        base = transformers.AutoModelForCausalLM.from_pretrained(TINY)
    except Exception as e:
        pytest.skip(f"tiny model unavailable: {e}")
    tok.chat_template = TEMPLATE
    torch.manual_seed(0)
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM")
    model = peft.get_peft_model(base, cfg, adapter_name="actor")
    if with_writer:
        model.add_adapter("writer", cfg)
        for n, p in model.named_parameters():
            if ".writer." in n:
                p.data.normal_(0, 0.02)
                p.requires_grad_(False)
    return PolicyModel(model, tok, chat_template_kwargs={}, micro_batch=4)


class TwoSearchPolicy(FakePolicy):
    """Searches twice (so turn 0 is a non-final search decision), then answers."""

    def generate(self, prompts, n=1, temperature=1.0, seed=None, **kw):
        out = super().generate(prompts, n, temperature, seed)
        return [[r if "already taken 1 step" not in p else "<think>more</think><search>again</search>" for r in row]
                for p, row in zip(prompts, out)]


class Samplers:
    def __init__(self):
        self.calls = []
        self.policy = TwoSearchPolicy(0.5)

    def __call__(self, view):
        outer = self

        class View:
            def generate(self, prompts, n=1, temperature=1.0, seed=None, **kw):
                outer.calls.append((view, "writer" if "episode_skill" in prompts[0] else "act"))
                if "episode_skill" in prompts[0]:
                    return [['{"episode_skill": "Search the key entity, then verify before answering."}'] * n
                            for _ in prompts]
                return outer.policy.generate(prompts, n, temperature, seed)

        return View()


def _questions(n=4):
    return [Question(f"nq-{i}", f"What is the capital of country {i}?", {"target": ["Paris"]}, "nq") for i in range(n)]


def _snapshot(pm, tag):
    return {n: p.detach().clone() for n, p in pm.model.named_parameters() if f".{tag}." in n}


@pytest.mark.parametrize("cond", ["seed_sync", "frozen_sft", "frozen_chv", "branch_adv", "grpo"])
def test_one_update_per_condition(tmp_path, env_factory, cond):
    pm = _pm(with_writer=cond == "frozen_chv")
    samplers = Samplers()
    cfg = Stage2Config(condition=cond, updates=1, questions_per_update=2, group_size=4, minibatches=2, lr=5e-2,
                       forks_per_update=2, branch_K=3, seed=1)
    tr = Stage2Trainer(pm, samplers, env_factory, _questions(), cfg, str(tmp_path))
    probe = ["Your question: what?\nNow it's your turn to respond."] * 2, ["<search>x</search>", "<answer>y</answer>"]
    base_before = [x.clone() for x in pm.token_logprobs(*probe, "base")]
    actor_before, writer_before = _snapshot(pm, "actor"), _snapshot(pm, "writer")

    log = tr.step(0)

    assert np.isfinite(log["loss"])
    assert any(not torch.equal(actor_before[n], p) for n, p in _snapshot(pm, "actor").items())
    assert all(torch.equal(writer_before[n], p) for n, p in _snapshot(pm, "writer").items())
    for a, b in zip(base_before, pm.token_logprobs(*probe, "base")):
        assert torch.allclose(a, b)
    opd = cond in ("seed_sync", "frozen_sft", "frozen_chv")
    assert (log["teacher_rows"] > 0) == opd
    assert (log["opd_loss"] != 0.0) == opd
    assert (log["branch_rows"] > 0) == (cond == "branch_adv")
    assert 0.0 <= log["f1"] <= 1.0 and log["actor_tokens"] > 0
    assert (log.get("writer_tokens", 0) > 0) == opd
    if opd:
        expected_view = {"seed_sync": "actor", "frozen_sft": "base", "frozen_chv": "writer"}[cond]
        assert {v for v, kind in samplers.calls if kind == "writer"} == {expected_view}
    if cond == "branch_adv":
        assert log["env_steps"] > 2 * 4 * 3 - 1  # main episodes (3 turns each) plus branch continuations


def test_env_step_cap_stops_training(tmp_path, env_factory):
    pm = _pm()
    cfg = Stage2Config(condition="grpo", updates=10, questions_per_update=2, group_size=2, env_step_cap=10, seed=2)
    tr = Stage2Trainer(pm, Samplers(), env_factory, _questions(), cfg, str(tmp_path))
    tr.train()
    logs = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert len(logs) == 1 and logs[0]["env_steps"] >= 10  # one update reaches the cap, then training stops
    assert (tmp_path / "final").exists()


def test_advantage_formulas():
    adv = grpo_advantages([1, 0, 0, 1, 1, 1], ["a", "a", "a", "a", "b", "b"])
    assert np.allclose(adv[:4], (np.array([1, 0, 0, 1]) - 0.5) / (np.std([1, 0, 0, 1], ddof=1) + 1e-6))
    assert np.allclose(adv[4:], 0)
    loo = loo_branch_advantages([1.0, 0.0, 0.0, 0.0])
    assert loo[0] > 0 > loo[1] and np.isclose(loo[1], loo[2])
    assert np.allclose(loo_branch_advantages([1.0, 1.0, 1.0]), 0)


def test_resume_continues_from_checkpoint(tmp_path, env_factory):
    cfg = Stage2Config(condition="seed_sync", updates=2, questions_per_update=2, group_size=2, lr=5e-2,
                       ckpt_every=1, seed=4)
    pm1 = _pm()
    Stage2Trainer(pm1, Samplers(), env_factory, _questions(), cfg, str(tmp_path)).train()
    saved = _snapshot(pm1, "actor")
    steps_after_2 = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])["env_steps"]

    pm2 = _pm()  # fresh process: new random LoRA init
    cfg.updates = 4
    synced = []
    tr = Stage2Trainer(pm2, Samplers(), env_factory, _questions(), cfg, str(tmp_path), on_update=synced.append)
    state = __import__("chv.checkpoint", fromlist=["load_checkpoint"]).load_checkpoint(
        str(tmp_path), pm2.model, "actor", tr.opt)
    assert state == {"next_update": 2, "env_steps": steps_after_2}
    assert all(torch.equal(saved[n], p) for n, p in _snapshot(pm2, "actor").items())
    assert len(tr.opt.state) > 0  # optimizer moments restored
    tr.train()
    logs = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [l["update"] for l in logs] == [0, 1, 2, 3]
    assert logs[2]["env_steps"] > steps_after_2 and (tmp_path / "DONE").exists()


def test_micro_batch_accumulation_matches_full_minibatch(tmp_path, env_factory):
    from chv.stage2.trainer import Row

    rows = [Row(f"Your question: q{i}?\nNow it's your turn to respond.", r, adv, "main",
                teacher_prompt=(f"skill\nYour question: q{i}?" if i % 2 else None))
            for i, (r, adv) in enumerate([("<search>a b</search>", 1.0), ("<answer>x</answer>", -0.5),
                                          ("<search>c</search>", 0.3), ("<answer>y z w</answer>", -1.2),
                                          ("<answer>v</answer>", 0.7)])]
    grads = {}
    for mbs in (1, 2, 64):
        pm = _pm()
        pm.micro_batch = mbs
        cfg = Stage2Config(condition="frozen_sft", minibatches=1, grad_clip=1e9, seed=0)
        tr = Stage2Trainer(pm, Samplers(), env_factory, _questions(), cfg, str(tmp_path / str(mbs)))
        prompts, resps = [r.prompt for r in rows], [r.response for r in rows]
        old = [x - 0.1 for x in pm.token_logprobs(prompts, resps, "actor")]  # off-policy: ratio != 1
        ref = [x + 0.05 for x in old]
        teacher = {i: pm.token_logprobs([rows[i].teacher_prompt], [resps[i]], "actor")[0] for i in (1, 3)}
        captured = {}
        tr.opt.step = lambda: captured.update({n: p.grad.clone() for n, p in pm.model.named_parameters()
                                               if p.grad is not None})
        logs = __import__("collections").defaultdict(list)
        pm.model.train()
        tr._minibatch_steps(rows, list(range(len(rows))), prompts, resps, old, ref, teacher, logs)
        grads[mbs] = (captured, logs["loss"][0])
    ref_g, ref_loss = grads[64]
    for mbs in (1, 2):
        g, loss = grads[mbs]
        assert abs(loss - ref_loss) < 1e-5
        assert all(torch.allclose(g[n], ref_g[n], atol=1e-6, rtol=1e-4) for n in ref_g)


def test_resume_drops_log_lines_after_checkpoint(tmp_path, env_factory):
    cfg = Stage2Config(condition="grpo", updates=3, questions_per_update=2, group_size=2, ckpt_every=2, seed=5)
    Stage2Trainer(_pm(), Samplers(), env_factory, _questions(), cfg, str(tmp_path)).train()
    (tmp_path / "DONE").unlink()
    cfg.updates = 4
    Stage2Trainer(_pm(), Samplers(), env_factory, _questions(), cfg, str(tmp_path)).train()
    logs = [json.loads(l)["update"] for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert logs == [0, 1, 2, 3]  # update 2 (after the checkpoint at 2) was logged once, not twice


def _cf_trainer(tmp_path, env_factory, cond, guidance="correct", lam=0.0, labels=None, diag=0):
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps(labels if labels is not None else {"nq-0": "answer", "nq-1": "search"}))
    pm = _pm()
    cfg = Stage2Config(condition=cond, updates=1, questions_per_update=4, group_size=2, minibatches=2, lr=5e-2, seed=1,
                       cf_labels=str(lab), cf_guidance=guidance, cf_lambda=lam, cf_diag=diag)
    return pm, Stage2Trainer(pm, Samplers(), env_factory, _questions(), cfg, str(tmp_path / "run"))


@pytest.mark.parametrize("guidance", ["correct", "fixed"])
def test_cf_guidance_only_at_l0_of_decisive_questions(tmp_path, env_factory, guidance):
    from chv.type_value import GUIDANCE
    pm, tr = _cf_trainer(tmp_path, env_factory, "cf_signed", guidance)
    rows, _, stats = tr.collect(0)
    guided = [r for r in rows if r.teacher_prompt]
    assert stats["cf_guided_rows"] == len(guided) == 4  # 2 decisive questions x group 2, first turn only
    assert all("already taken" not in r.prompt for r in guided)  # L0 prompts
    for r in guided:
        want = "answer" if ("country 0" in r.prompt and guidance == "correct") else "search"
        assert GUIDANCE[want] in r.teacher_prompt and r.teacher_prompt.endswith(r.teacher_prompt[-10:])
        other = "search" if want == "answer" else "answer"
        assert GUIDANCE[other] not in r.teacher_prompt
    assert stats["cf_guided_answer_rows"] == 2


def test_cf_signed_lambda_zero_equals_grpo_and_lambda_changes_update(tmp_path, env_factory):
    results = {}
    for name, cond, lam in (("grpo", "grpo", 0.0), ("s0", "cf_signed", 0.0), ("s5", "cf_signed", 5.0)):
        d = tmp_path / name
        d.mkdir()
        if cond == "grpo":
            pm = _pm()
            cfg = Stage2Config(condition="grpo", updates=1, questions_per_update=4, group_size=2, minibatches=2,
                               lr=5e-2, seed=1)
            tr = Stage2Trainer(pm, Samplers(), env_factory, _questions(), cfg, str(d / "run"))
        else:
            pm, tr = _cf_trainer(d, env_factory, cond, lam=lam)
        log = tr.step(0)
        assert log["opd_loss"] == 0.0
        results[name] = _snapshot(pm, "actor")
    assert all(torch.allclose(results["grpo"][n], results["s0"][n]) for n in results["grpo"])
    assert any(not torch.allclose(results["grpo"][n], results["s5"][n]) for n in results["grpo"])


def test_cf_gated_uses_opd_loss(tmp_path, env_factory):
    pm, tr = _cf_trainer(tmp_path, env_factory, "cf_gated")
    log = tr.step(0)
    assert log["teacher_rows"] == 4 and log["opd_loss"] != 0.0


def test_cf_config_requires_labels():
    with pytest.raises(ValueError):
        Stage2Config(condition="cf_signed")
    with pytest.raises(ValueError):
        Stage2Config(condition="cf_signed", cf_labels="x.json", cf_guidance="shuffled")


def test_cf_diag_logs_decision_token_and_grad_split_without_changing_the_update(tmp_path, env_factory):
    snaps, logs = {}, {}
    for diag in (0, 1):
        d = tmp_path / f"d{diag}"
        d.mkdir()
        pm, tr = _cf_trainer(d, env_factory, "cf_signed", lam=0.1, diag=diag)
        logs[diag] = tr.step(0)
        snaps[diag] = _snapshot(pm, "actor")
    assert all(torch.allclose(snaps[0][n], snaps[1][n]) for n in snaps[0])  # diagnostics are side-effect free
    assert "cf_diag" not in logs[0] and "grad_split" not in logs[0]
    dg, gs = logs[1]["cf_diag"], logs[1]["grad_split"]
    assert dg["n_guided"] == 4 and dg["coverage"] == 1.0  # every guided first-turn response has its tag located
    assert dg["answer"]["n"] == 2 and dg["search"]["n"] == 2
    assert dg["answer"]["chose_guided_share"] == 0.0  # the fake policy always searches first
    assert gs["grpo_norm"] >= 0 and gs["aux_norm"] > 0 and np.isfinite(gs["sum_norm"])
    assert 0.0 <= logs[1]["valid_rate"] <= 1.0 and logs[1]["grad_norm"] > 0


@pytest.mark.parametrize("cond,guidance", [("cf_distill", "correct"), ("cf_distill", "fixed"), ("cf_label", "correct")])
def test_dp_conditions_train_the_decision_position(tmp_path, env_factory, cond, guidance):
    from chv.logprobs import next_token_logprobs

    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps({"nq-0": "answer", "nq-1": "search"}))
    pm = _pm()
    cfg = Stage2Config(condition=cond, updates=1, questions_per_update=4, group_size=2, minibatches=2, lr=5e-2,
                       seed=1, cf_labels=str(lab), cf_guidance=guidance, cf_beta=1.0, cf_diag=1)
    tr = Stage2Trainer(pm, Samplers(), env_factory, _questions(), cfg, str(tmp_path / "run"))
    rows, _, _ = tr.collect(0)
    assert not any(r.teacher_prompt for r in rows)  # no guided rows: the term acts at the decision position only
    dp = tr._dp_setup()
    assert dp["qids"] == ["nq-0", "nq-1"] and dp["labels"] == ["answer", "search"]
    if cond == "cf_distill":
        assert dp["teacher_logq"].shape[0] == 2
        assert np.isclose(float(dp["teacher_logq"].exp().sum(-1)[0]), 1.0, atol=1e-4)
        assert tr._dp_measure()["answer"]["dp_loss"] >= 0
        # the tiny random model ignores the guidance text; give the teacher a sharp answer-tag preference
        sharp = torch.full_like(dp["teacher_logq"], -30.0)
        sharp[:, dp["tid"]["answer"]] = 0.0
        dp["teacher_logq"] = torch.log_softmax(sharp, -1)
    before = tr._dp_measure()
    log = tr.step(0)
    assert log["dp_fit"]["answer"]["n"] == 1 and log["dp_loss"] > 0
    assert log["grad_split"]["aux_norm"] > 0 and log["grad_split"]["grpo_norm"] >= 0
    after = tr._dp_measure()
    assert after["answer"]["dp_loss"] < before["answer"]["dp_loss"]  # one strong step fits the training state
    # the helper equals slicing full logits
    seq = pm.prompt_ids(dp["prompts"][0]) + pm.tok("<", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        a = next_token_logprobs(pm.model, [seq], 0)[0]
        b = torch.log_softmax(pm.model(input_ids=torch.tensor([seq])).logits[0, -1].float(), -1)
    assert torch.allclose(a, b, atol=1e-4)
