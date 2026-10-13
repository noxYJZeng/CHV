"""Stage-1 writer training: GRPO on a LoRA writer with the actor and the scorer frozen.

Each update samples source episodes and target fork states from the training bank. The writer
writes M skills per source episode; each skill's reward is computed by the frozen scorer pi_0
(the base model with the LoRA adapter disabled) and the skills of one source are compared by GRPO.

Reward modes (all share SEED's format terms from ``seed.skill_gen.compute_skill_gen_reward``, so
writers differ only in the downstream component):
  chv            mean over targets of Cov_k(sigma(beta * Delta_s), G), targets from *other* questions
                 of the same data source
  same_question  the same covariance, but on forks of the source episode's own question (ablation)
  likelihood     SEED's likelihood-gain writer: mean Delta_s over the source episode's own response
                 tokens, zeroed for failed episodes (secondary baseline)
  trajectory     (2 * R(tau) - 1) * mean Delta_s over the source episode's query/answer tokens
                 (trajectory-level A * delta, LOPD-style ablation)

For the target-based modes, ``target_reward`` picks the per-target score: ``cov`` (the covariance
above) or ``ha`` (HA - 0.5 on the target's siblings: pairwise sign agreement of Delta with G, which
does not shrink with |Delta|). ``min_gap`` keeps only target forks whose sibling returns span more
than that range (forks with tied returns carry no signal for either score).
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from chv.checkpoint import load_checkpoint, save_checkpoint
from chv.fork import Fork, final_answer
from chv.returns import RETURN_KINDS, f1_score, returns_matrix
from chv.logprobs import response_logprobs
from chv.reward import group_advantages, ha_reward, writer_reward
from chv.scorer import DeltaScorer
from chv.tokens import WRITER_MAX_PROMPT_TOKENS, chat_prompt_ids
from chv.search_episode import Episode
from chv.writer_prompt import copied_strings, parse_skill, writer_prompt
from seed.skill_gen import SkillGenRewardConfig, compute_skill_gen_reward

MAX_SKILL_TOKENS = 192
REWARD_MODES = ("chv", "same_question", "likelihood", "trajectory")
TARGET_REWARDS = ("cov", "ha")


@dataclass
class TrainConfig:
    updates: int = 100
    sources_per_update: int = 64
    targets_per_update: int = 32
    targets_per_skill: int = 4
    M: int = 4
    temperature: float = 1.0
    max_new_tokens: int = 384
    lr: float = 2e-5
    kl_coef: float = 0.01
    grad_clip: float = 1.0
    micro_batch: int = 4
    gate_beta: float = 5.0
    reward_mode: str = "chv"
    returns: str = "em"  # sibling-return definition: "em" (preregistered) or "f1" (amendment 2026-10-12)
    downstream_coef: float = 1.0
    target_reward: str = "cov"  # per-target score for chv/same_question: "cov" (preregistered) or "ha"
    min_gap: float = 0.0  # keep target forks with max(G) - min(G) > min_gap (0 keeps every fork)
    seed: int = 17
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    save_every: int = 25
    ckpt_every: int = 5  # resumable checkpoint frequency (ICE jobs stop after 16 h)

    def __post_init__(self):
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        if self.returns not in RETURN_KINDS:
            raise ValueError(f"returns must be one of {RETURN_KINDS}")
        if self.target_reward not in TARGET_REWARDS:
            raise ValueError(f"target_reward must be one of {TARGET_REWARDS}")


GenerateFn = Callable[[List[str], int], List[List[Dict]]]  # prompts, n -> [{"text", "ids"}] per prompt


class WriterTrainer:
    def __init__(self, model, tokenizer, forks: Sequence[Fork], episodes: Dict[str, Episode], cfg: TrainConfig,
                 out_dir: str, generate_fn: Optional[GenerateFn] = None, chat_template_kwargs: Optional[Dict] = None,
                 on_update: Optional[Callable[[object], None]] = None):
        """``model`` is a PEFT model whose adapter is the writer; with the adapter disabled it is pi_0.
        ``on_update(model)`` runs after every optimizer step (and once at start), e.g. to sync vLLM."""
        self.model, self.tok, self.cfg = model, tokenizer, cfg
        self.adapter = model.active_adapter if isinstance(model.active_adapter, str) else model.active_adapter[0]
        self.kw = {"enable_thinking": False} if chat_template_kwargs is None else chat_template_kwargs
        self.forks = [f for f in forks if cfg.min_gap <= 0 or np.ptp(returns_matrix(f, cfg.returns).mean(1)) > cfg.min_gap]
        if not self.forks:
            raise ValueError(f"no training fork has a return gap above min_gap={cfg.min_gap}")
        self.episodes = episodes
        self.sources = [episodes[k] for k in sorted(episodes)]
        self.forks_by_src = defaultdict(list)
        self.forks_by_qid = defaultdict(list)
        for f in self.forks:
            self.forks_by_src[f.data_source].append(f)
            self.forks_by_qid[f.qid].append(f)
        self.scorer = DeltaScorer(model, tokenizer, chat_template_kwargs=self.kw, span_only=True)
        self.scorer_all = DeltaScorer(model, tokenizer, chat_template_kwargs=self.kw, span_only=False)
        self.base_cache: Dict[str, np.ndarray] = {}
        self.fmt_cfg = SkillGenRewardConfig(downstream_gain_coef=cfg.downstream_coef)
        self.opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
        self.generate_fn = generate_fn or self._hf_generate
        self.on_update = on_update
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))

    # ----------------------------------------------------------------- generation
    def _chat_ids(self, text: str) -> List[int]:
        return chat_prompt_ids(self.tok, text, WRITER_MAX_PROMPT_TOKENS, self.kw)

    @torch.no_grad()
    def _hf_generate(self, prompts: List[str], n: int) -> List[List[Dict]]:
        dev = next(self.model.parameters()).device
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        out = []
        for p in prompts:
            ids = torch.tensor([self._chat_ids(p)], device=dev)
            gen = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                      temperature=self.cfg.temperature, top_p=1.0, max_new_tokens=self.cfg.max_new_tokens,
                                      num_return_sequences=n, pad_token_id=pad)
            row = []
            for g in gen[:, ids.shape[1]:].tolist():
                if self.tok.eos_token_id in g:
                    g = g[:g.index(self.tok.eos_token_id) + 1]
                row.append({"ids": g, "text": self.tok.decode(g, skip_special_tokens=True)})
            out.append(row)
        return out

    # ----------------------------------------------------------------- reward
    def _skill_text(self, raw: str) -> str:
        skill = parse_skill(raw) or ""
        ids = self.tok(skill, add_special_tokens=False)["input_ids"]
        return self.tok.decode(ids[:MAX_SKILL_TOKENS]) if len(ids) > MAX_SKILL_TOKENS else skill

    def _fork_deltas(self, fk: Fork, skill: str) -> np.ndarray:
        resps = [s.response for s in fk.siblings]
        with self.model.disable_adapter():
            if fk.fork_id not in self.base_cache:
                self.base_cache[fk.fork_id] = self.scorer.mean_logprobs([fk.prompt] * len(resps), resps)
            return self.scorer.deltas(fk.prompt, resps, skill, base=self.base_cache[fk.fork_id])

    def _episode_gain(self, ep: Episode, skill: str, all_tokens: bool) -> float:
        sc = self.scorer_all if all_tokens else self.scorer
        with self.model.disable_adapter():
            ds = [sc.deltas(t.prompt, [t.response], skill)[0] for t in ep.turns]
        return float(np.mean(ds)) if ds else 0.0

    def _episode_return(self, ep: Episode) -> float:
        """Source-episode return under the configured definition (trajectory-level ablation)."""
        if self.cfg.returns == "f1":
            return f1_score(final_answer(ep), list(ep.q.ground_truth.get("target", [])))
        return float(ep.reward or 0.0)

    def downstream(self, skill: str, src: Episode, targets: List[Fork]) -> float:
        if not skill:
            return 0.0
        mode = self.cfg.reward_mode
        if mode in ("chv", "same_question"):
            if not targets:
                return 0.0
            deltas = [self._fork_deltas(f, skill) for f in targets]
            Gs = [returns_matrix(f, self.cfg.returns).mean(1) for f in targets]
            if self.cfg.target_reward == "ha":
                return ha_reward(deltas, Gs)
            return writer_reward(deltas, Gs, beta=self.cfg.gate_beta)
        if mode == "likelihood":
            return self._episode_gain(src, skill, all_tokens=True)
        return (2.0 * self._episode_return(src) - 1.0) * self._episode_gain(src, skill, all_tokens=False)

    def targets_for(self, src: Episode, update_targets: List[Fork], rng: random.Random) -> List[Fork]:
        k = self.cfg.targets_per_skill
        if self.cfg.reward_mode == "same_question":
            return self.forks_by_qid.get(src.q.qid, [])[:k]
        if self.cfg.reward_mode != "chv":
            return []
        pool = [f for f in update_targets if f.data_source == src.q.data_source and f.qid != src.q.qid]
        if len(pool) < k:  # fall back to the whole training bank of the same type
            have = {f.fork_id for f in pool}
            extra = [f for f in self.forks_by_src[src.q.data_source] if f.qid != src.q.qid and f.fork_id not in have]
            pool += rng.sample(extra, min(k - len(pool), len(extra)))
        return rng.sample(pool, min(k, len(pool)))

    # ----------------------------------------------------------------- update
    def _sample_update(self, rng: random.Random):
        srcs = rng.sample(self.sources, min(self.cfg.sources_per_update, len(self.sources)))
        types = sorted(self.forks_by_src)
        per = max(1, self.cfg.targets_per_update // max(1, len(types)))
        targets = [f for t in types for f in rng.sample(self.forks_by_src[t], min(per, len(self.forks_by_src[t])))]
        return srcs, targets

    def _policy_loss(self, items: List[Dict]) -> float:
        """GRPO surrogate (one on-policy step, ratio = 1) plus k3 KL to pi_0 on completion tokens."""
        dev = next(self.model.parameters()).device
        active = [it for it in items if abs(it["adv"]) > 1e-8]
        if not active:
            return 0.0
        self.model.train()  # gradient checkpointing only runs in train mode; no dropout, so values are unchanged
        try:
            return self._policy_loss_active(active)
        finally:
            self.model.eval()

    def _policy_loss_active(self, active: List[Dict]) -> float:
        self.opt.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(0, len(active), self.cfg.micro_batch):
            chunk = active[i:i + self.cfg.micro_batch]
            for it in chunk:
                p, c = it["prompt_ids"], it["completion_ids"]
                if not c:
                    continue
                pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
                logp = response_logprobs(self.model, [p], [c], pad)[0]
                with torch.no_grad(), self.model.disable_adapter():
                    ref = response_logprobs(self.model, [p], [c], pad)[0]
                diff = ref - logp
                kl = (torch.exp(diff) - diff - 1).mean()
                loss = (-it["adv"] * logp.mean() + self.cfg.kl_coef * kl) / len(active)
                loss.backward()
                total += float(loss.item())
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.cfg.grad_clip)
        self.opt.step()
        return total

    def step(self, u: int) -> Dict:
        t0 = time.time()
        rng = random.Random(self.cfg.seed * 100_003 + u)
        srcs, update_targets = self._sample_update(rng)
        prompts = [writer_prompt(s) for s in srcs]
        gens = self.generate_fn(prompts, self.cfg.M)

        items, stats = [], defaultdict(list)
        for src, prompt, row in zip(srcs, prompts, gens):
            targets = self.targets_for(src, update_targets, rng)
            rewards = []
            for g in row:
                skill = self._skill_text(g["text"])
                comp = self.downstream(skill, src, targets)
                info = compute_skill_gen_reward(
                    downstream_logprob_gain=comp,
                    episode_success=src.reward if self.cfg.reward_mode == "likelihood" else None,
                    valid_json=parse_skill(g["text"]) is not None, episode_skill=skill, step_skills={},
                    raw_output=g["text"], config=self.fmt_cfg)
                rewards.append(info["reward"])
                stats["downstream"].append(comp)
                stats["valid_json"].append(info["valid_json"])
                stats["copied"].append(float(bool(copied_strings(skill, src))))
                stats["skill_tokens"].append(len(self.tok(skill, add_special_tokens=False)["input_ids"]))
            adv = group_advantages(rewards)
            stats["reward"] += rewards
            stats["zero_adv_group"].append(float(np.allclose(adv, 0)))
            p_ids = self._chat_ids(prompt)
            for g, a in zip(row, adv):
                c_ids = g.get("ids") or self.tok(g["text"], add_special_tokens=False)["input_ids"]
                items.append({"prompt_ids": p_ids, "completion_ids": c_ids, "adv": float(a)})

        loss = self._policy_loss(items)
        if self.on_update:
            self.on_update(self.model)
        log = {"update": u, "loss": loss, "seconds": time.time() - t0,
               **{f"{k}_mean": float(np.mean(v)) for k, v in stats.items()},
               "downstream_std": float(np.std(stats["downstream"]))}
        with (self.out / "log.jsonl").open("a") as f:
            f.write(json.dumps(log) + "\n")
        return log

    def save(self, tag: str) -> Path:
        path = self.out / tag
        self.model.save_pretrained(str(path))
        return path

    def train(self) -> None:
        state = load_checkpoint(str(self.out), self.model, self.adapter, self.opt)
        start = state["next_update"] if state else 0
        if not state and (self.out / "log.jsonl").exists():  # a crashed attempt before the first checkpoint
            (self.out / "log.jsonl").rename(self.out / f"log.discarded.{int(time.time())}.jsonl")
        if self.on_update:
            self.on_update(self.model)  # sampler starts from the current (possibly restored) writer
        for u in range(start, self.cfg.updates):
            self.step(u)
            if (u + 1) % self.cfg.save_every == 0 or u + 1 == self.cfg.updates:
                self.save(f"update_{u + 1}")
            if (u + 1) % self.cfg.ckpt_every == 0 or u + 1 == self.cfg.updates:
                save_checkpoint(str(self.out), self.model, self.adapter, self.opt, {"next_update": u + 1})


def load_bank(path: str) -> List[Fork]:
    return [Fork.from_dict(json.loads(l)) for l in Path(path).read_text().splitlines() if l.strip()]


def load_episodes(path: str) -> Dict[str, Episode]:
    eps = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            ep = Episode.from_dict(json.loads(line))
            eps[ep.q.qid] = ep
    return eps
