import json
import random

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from chv.fork import Fork, Sibling  # noqa: E402
from chv.search_episode import Episode, Question, Turn, build_prompt  # noqa: E402
from chv.writer_trainer import TrainConfig, WriterTrainer  # noqa: E402

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"


def _model():
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TINY)
        base = transformers.AutoModelForCausalLM.from_pretrained(TINY)
    except Exception as e:
        pytest.skip(f"tiny model unavailable: {e}")
    tok.chat_template = TEMPLATE
    torch.manual_seed(0)
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, target_modules="all-linear",
                                                      task_type="CAUSAL_LM"))
    return model, tok


def _data(n_per=6):
    rng = np.random.default_rng(0)
    forks, eps = [], {}
    for src in ("nq", "hotpotqa"):
        for i in range(n_per):
            q = Question(f"{src}-{i}", f"Who wrote book {i}?", {"target": [f"Author {i}"]}, src)
            t0 = Turn(build_prompt(q.question, []), f"<think>a</think><search>book {i} author</search>",
                      f"<search>book {i} author</search>", True, information='<information>{"result": "Doc 1: x"}</information>')
            t1 = Turn(build_prompt(q.question, [t0]), f"<answer>Author {i}</answer>", f"<answer>Author {i}</answer>", True)
            ep = Episode(q=q, turns=[t0, t1], done=True, reward=float(i % 2))
            eps[q.qid] = ep
            sibs = [Sibling(response=f"<search>query {k}</search>", action=f"<search>query {k}</search>",
                            returns=rng.integers(0, 2, size=4).astype(float).tolist()) for k in range(4)]
            forks.append(Fork(fork_id=f"{q.qid}@0", qid=q.qid, data_source=src, turn_index=0,
                              state={}, prompt=t0.prompt, siblings=sibs))
    return forks, eps


SKILLS = ['{"episode_skill": "Search the title first."}', '{"episode_skill": "Verify the entity before answering."}',
          'not json at all', '{"episode_skill": "Reformulate the query with key attributes."}']


def stub_generate(prompts, n):
    return [[{"text": SKILLS[j % len(SKILLS)]} for j in range(n)] for _ in prompts]


@pytest.mark.parametrize("mode", ["chv", "same_question", "likelihood", "trajectory"])
def test_one_update_each_mode(tmp_path, mode):
    model, tok = _model()
    forks, eps = _data()
    cfg = TrainConfig(updates=1, sources_per_update=4, targets_per_update=4, targets_per_skill=2, M=4,
                      reward_mode=mode, lr=1e-2, micro_batch=2, seed=1)
    tr = WriterTrainer(model, tok, forks, eps, cfg, str(tmp_path), generate_fn=stub_generate, chat_template_kwargs={})
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    log = tr.step(0)
    assert np.isfinite(log["loss"]) and log["valid_json_mean"] == pytest.approx(0.75)
    changed = any(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    assert changed  # the invalid-JSON skill always gets a lower reward, so advantages are non-zero
    assert json.loads((tmp_path / "log.jsonl").read_text().splitlines()[0])["update"] == 0


def test_targets_are_cross_question_same_type(tmp_path):
    model, tok = _model()
    forks, eps = _data()
    cfg = TrainConfig(targets_per_skill=4, reward_mode="chv")
    tr = WriterTrainer(model, tok, forks, eps, cfg, str(tmp_path), generate_fn=stub_generate, chat_template_kwargs={})
    rng = random.Random(0)
    src = eps["nq-0"]
    for _ in range(20):
        ts = tr.targets_for(src, forks[:3], rng)
        assert len(ts) == 4 and all(f.data_source == "nq" and f.qid != "nq-0" for f in ts)
    tr.cfg.reward_mode = "same_question"
    assert [f.qid for f in tr.targets_for(src, forks, rng)] == ["nq-0"]


def test_scorer_stays_frozen_after_training(tmp_path):
    model, tok = _model()
    forks, eps = _data()
    cfg = TrainConfig(updates=2, sources_per_update=4, targets_per_update=4, targets_per_skill=2, lr=5e-2, seed=2)
    tr = WriterTrainer(model, tok, forks, eps, cfg, str(tmp_path), generate_fn=stub_generate, chat_template_kwargs={})
    fk = forks[0]
    resps = [s.response for s in fk.siblings]
    with model.disable_adapter():
        ref = tr.scorer.mean_logprobs([fk.prompt] * 4, resps)
    tr.train()
    with model.disable_adapter():
        after = tr.scorer.mean_logprobs([fk.prompt] * 4, resps)
    assert np.allclose(ref, after, atol=1e-6)
    assert (tmp_path / "update_2" / "adapter_config.json").exists()


def test_default_hf_generation_path(tmp_path):
    model, tok = _model()
    forks, eps = _data(n_per=3)
    cfg = TrainConfig(updates=1, sources_per_update=2, targets_per_update=2, targets_per_skill=1, M=2,
                      max_new_tokens=8, seed=3)
    tr = WriterTrainer(model, tok, forks, eps, cfg, str(tmp_path), chat_template_kwargs={})
    log = tr.step(0)  # random tiny model: outputs are not JSON, so every group is all-equal (zero advantage)
    assert log["valid_json_mean"] == 0.0 and log["zero_adv_group_mean"] == 1.0 and log["loss"] == 0.0


def test_writer_resume(tmp_path):
    forks, eps = _data()
    cfg = TrainConfig(updates=2, sources_per_update=2, targets_per_update=2, targets_per_skill=1, M=4, lr=1e-2,
                      ckpt_every=1, save_every=100, seed=5)
    m1, tok = _model()
    WriterTrainer(m1, tok, forks, eps, cfg, str(tmp_path), generate_fn=stub_generate, chat_template_kwargs={}).train()
    saved = {n: p.detach().clone() for n, p in m1.named_parameters() if p.requires_grad}
    m2, tok2 = _model()
    cfg.updates = 3
    WriterTrainer(m2, tok2, forks, eps, cfg, str(tmp_path), generate_fn=stub_generate, chat_template_kwargs={}).train()
    logs = [json.loads(l)["update"] for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert logs == [0, 1, 2]
    assert (tmp_path / "update_3" / "adapter_config.json").exists()
    m3, _ = _model()
    from chv.checkpoint import load_checkpoint
    opt = torch.optim.AdamW([p for p in m3.parameters() if p.requires_grad], lr=1e-2)
    assert load_checkpoint(str(tmp_path), m3, "default", opt) == {"next_update": 3}
    assert not all(torch.equal(saved[n], p) for n, p in m3.named_parameters() if p.requires_grad)  # moved on


def test_f1_returns_change_the_chv_reward(tmp_path):
    from chv.fork import Fork, Sibling

    model, tok = _model()
    forks, eps = _data()
    # targets where EM ties (all 0) but F1 separates the siblings
    for f in forks:
        golds = f.state.get("q", {}).get("ground_truth", {}).get("target") if f.state else None
        f.state = {"q": {"ground_truth": {"target": ["Jane Austen"]}}}
        f.siblings = [Sibling(s.response, s.action, returns=[0.0, 0.0], answers=[a, a])
                      for s, a in zip(f.siblings, ["Jane Austen", "Austen", "Jane", "Dickens"])]
    src = eps["nq-0"]
    base = TrainConfig(targets_per_skill=2, reward_mode="chv", returns="em")
    tr_em = WriterTrainer(model, tok, forks, eps, base, str(tmp_path / "em"), generate_fn=stub_generate,
                          chat_template_kwargs={})
    targets = [f for f in forks if f.qid != src.q.qid and f.data_source == src.q.data_source][:2]
    assert tr_em.downstream("Search the author first.", src, targets) == 0.0  # EM: all returns tied
    tr_f1 = WriterTrainer(model, tok, forks, eps, TrainConfig(targets_per_skill=2, reward_mode="chv", returns="f1"),
                          str(tmp_path / "f1"), generate_fn=stub_generate, chat_template_kwargs={})
    assert tr_f1.downstream("Search the author first.", src, targets) != 0.0


def test_policy_loss_runs_in_train_mode(tmp_path):
    model, tok = _model()
    forks, eps = _data()
    cfg = TrainConfig(updates=1, sources_per_update=2, targets_per_update=2, targets_per_skill=1, M=4, seed=6)
    tr = WriterTrainer(model, tok, forks, eps, cfg, str(tmp_path), generate_fn=stub_generate, chat_template_kwargs={})
    modes = []
    orig = tr._policy_loss_active
    tr._policy_loss_active = lambda active: (modes.append(model.training), orig(active))[1]
    tr.step(0)
    assert modes == [True] and model.training is False  # checkpointing needs train mode; restored afterwards


def test_ha_reward_and_min_gap(tmp_path):
    from chv.reward import ha_reward

    assert ha_reward([[0.3, 0.1, 0.2]], [[1.0, 0.0, 0.5]]) == pytest.approx(0.5)
    assert ha_reward([[0.1, 0.3]], [[1.0, 0.0]]) == pytest.approx(-0.5)
    assert ha_reward([[0.1, 0.3]], [[1.0, 1.0]]) == 0.0  # tied returns carry no signal
    model, tok = _model()
    forks, eps = _data()
    gaps = [np.ptp(f.returns_matrix().mean(1)) for f in forks]
    cfg = TrainConfig(updates=1, sources_per_update=4, targets_per_update=4, targets_per_skill=2, M=4,
                      reward_mode="chv", target_reward="ha", min_gap=0.25, returns="em", micro_batch=2, seed=1)
    tr = WriterTrainer(model, tok, forks, eps, cfg, str(tmp_path), generate_fn=stub_generate, chat_template_kwargs={})
    assert len(tr.forks) == sum(g > 0.25 for g in gaps) < len(forks)
    assert np.isfinite(tr.step(0)["loss"])
