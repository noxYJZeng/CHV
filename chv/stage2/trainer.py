"""Stage-2 trainer: one update loop shared by all conditions."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from chv.checkpoint import load_checkpoint, save_checkpoint
from chv.fork import build_forks, final_answer, select_fork_turn
from chv.returns import f1_score
from chv.scorer import skill_prompt
from chv.tokens import WRITER_MAX_PROMPT_TOKENS
from chv.search_episode import Episode, EnvFactory, Question, new_episode, run_episodes
from chv.stage2.advantages import episode_score, grpo_advantages, loo_branch_advantages
from chv.stage2.losses import seed_actor_loss
from chv.stage2.models import PolicyModel
from chv.writer_prompt import parse_skill, writer_prompt

CONDITIONS = ("seed_sync", "frozen_sft", "frozen_chv", "branch_adv", "grpo", "cf_signed", "cf_gated", "cf_distill",
              "cf_label")
CF_CONDITIONS = ("cf_signed", "cf_gated")  # step 1b of chv/CF_PLAN.md: label guidance at L0 decisive states
DP_CONDITIONS = ("cf_distill", "cf_label")  # Amendment 5: supervision at the L0 decision position (no guided rows)
WRITER_VIEW = {"seed_sync": "actor", "frozen_sft": "base", "frozen_chv": "writer"}
MAX_SKILL_TOKENS = 192


def _golds(ep: Episode) -> List[str]:
    gt = ep.q.ground_truth
    return list(gt["target"] if isinstance(gt, dict) else gt)


@dataclass
class Stage2Config:
    condition: str = "seed_sync"
    updates: int = 100
    questions_per_update: int = 64
    group_size: int = 8
    env_step_cap: int = 0  # 0 = no cap; otherwise stop once cumulative env steps (incl. branches) reach it
    temperature: float = 1.0
    lr: float = 1e-5
    minibatches: int = 4
    clip_ratio: float = 0.2
    opd_coef: float = 0.01
    opd_gate_beta: float = 5.0
    kl_coef: float = 0.001
    grad_clip: float = 1.0
    forks_per_update: int = 32
    branch_K: int = 4
    seed: int = 17
    save_every: int = 25
    ckpt_every: int = 5  # resumable checkpoint frequency (ICE jobs stop after 16 h)
    cf_labels: str = ""  # step 1b: JSON {qid: "search" | "answer"} for the decisive L0 training states
    cf_guidance: str = "correct"  # "correct" = the state's label text; "fixed" = the search text at the same states
    cf_lambda: float = 0.0  # cf_signed: A_tok = A_ep + cf_lambda * clip(l_guided - l_plain, -1, 1)
    cf_diag: int = 0  # 1: log where the signed term acts (decision-token delta) and GRPO vs aux gradient norms
    cf_beta: float = 0.0  # cf_distill / cf_label: L = L_GRPO + cf_beta * mean over decisive L0 states of the DP loss

    def __post_init__(self):
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        if self.condition in CF_CONDITIONS + DP_CONDITIONS and (
                not self.cf_labels or self.cf_guidance not in ("correct", "fixed")):
            raise ValueError("cf conditions need cf_labels and cf_guidance in {correct, fixed}")


@dataclass
class Row:
    prompt: str
    response: str
    adv: float
    kind: str  # "main" | "branch"
    teacher_prompt: Optional[str] = None
    guide: Optional[str] = None  # cf conditions: the guided action type shown to the teacher


class Stage2Trainer:
    def __init__(self, pm: PolicyModel, samplers: Callable[[str], object], envs: EnvFactory,
                 questions: Sequence[Question], cfg: Stage2Config, out_dir: str,
                 on_update: Optional[Callable[[PolicyModel], None]] = None):
        """``samplers(view)`` returns a Policy for view in {"actor", "base", "writer"}; ``on_update`` syncs the
        actor weights into the sampler after each optimizer update (vLLM)."""
        if cfg.condition == "frozen_chv" and not pm.has_writer:
            raise ValueError("frozen_chv needs the Stage-1 writer adapter loaded as 'writer'")
        self.pm, self.samplers, self.envs, self.cfg = pm, samplers, envs, cfg
        self.questions = list(questions)
        self.on_update = on_update
        self.opt = torch.optim.AdamW(pm.actor_parameters(), lr=cfg.lr)
        self.env_steps = 0
        self.cf_labels = (json.loads(Path(cfg.cf_labels).read_text())
                          if cfg.condition in CF_CONDITIONS + DP_CONDITIONS else {})
        self._dp = None
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
        if on_update:
            on_update(pm)

    # ------------------------------------------------------------------ data
    def _ntok(self, texts) -> int:
        return sum(len(self.pm.tok(t, add_special_tokens=False)["input_ids"]) for t in texts)

    def _skills(self, eps: List[Episode]) -> List[str]:
        sampler = self.samplers(WRITER_VIEW[self.cfg.condition])
        outs = sampler.generate([writer_prompt(ep) for ep in eps], n=1, temperature=0.0, seed=0,
                                max_prompt_tokens=WRITER_MAX_PROMPT_TOKENS)
        self._writer_tokens = self._ntok(o[0] for o in outs)
        skills = []
        for o in outs:
            s = parse_skill(o[0]) or ""
            ids = self.pm.tok(s, add_special_tokens=False)["input_ids"]
            skills.append(self.pm.tok.decode(ids[:MAX_SKILL_TOKENS]) if len(ids) > MAX_SKILL_TOKENS else s)
        return skills

    def collect(self, u: int):
        cfg = self.cfg
        rng = random.Random(cfg.seed * 1_000_003 + u)
        qs = rng.sample(self.questions, min(cfg.questions_per_update, len(self.questions)))
        actor = self.samplers("actor")
        eps = run_episodes([new_episode(q) for q in qs for _ in range(cfg.group_size)], actor, self.envs,
                           temperature=cfg.temperature, seed=cfg.seed * 7919 + u)
        steps = sum(len(ep.turns) for ep in eps)
        scores = [episode_score(ep.reward or 0.0, sum(not t.valid for t in ep.turns)) for ep in eps]
        groups = [ep.q.qid for ep in eps]
        adv = grpo_advantages(scores, groups)
        self._last_episodes = {"adv": adv, "scores": scores, "groups": groups}  # step-1b lambda calibration
        rows = [Row(t.prompt, t.response, float(a), "main") for ep, a in zip(eps, adv) for t in ep.turns]
        stats = {"em": float(np.mean([ep.reward or 0.0 for ep in eps])),
                 "f1": float(np.mean([f1_score(final_answer(ep), _golds(ep)) for ep in eps])),
                 "turns": float(np.mean([len(ep.turns) for ep in eps])),
                 "valid_rate": float(np.mean([t.valid for ep in eps for t in ep.turns])) if steps else float("nan"),
                 "actor_tokens": self._ntok(t.response for ep in eps for t in ep.turns)}

        if cfg.condition in WRITER_VIEW:
            skills = self._skills(eps)
            i = 0
            for ep, skill in zip(eps, skills):
                for _ in ep.turns:
                    if skill:
                        rows[i].teacher_prompt = skill_prompt(rows[i].prompt, skill)
                    i += 1
            stats["skill_parse_rate"] = float(np.mean([bool(s) for s in skills]))
            stats["writer_tokens"] = self._writer_tokens

        if cfg.condition in CF_CONDITIONS:
            from chv.type_value import GUIDANCE

            n = 0
            i = 0
            for ep in eps:  # the teacher sees the guidance at the L0 step (first turn) of decisive questions only
                lab = self.cf_labels.get(ep.q.qid)
                if lab and ep.turns:
                    g = lab if cfg.cf_guidance == "correct" else "search"
                    rows[i].teacher_prompt = skill_prompt(rows[i].prompt, GUIDANCE[g])
                    rows[i].guide = g
                    n += 1
                i += len(ep.turns)
            stats["cf_guided_rows"] = n
            stats["cf_guided_answer_rows"] = sum(bool(self.cf_labels.get(ep.q.qid) == "answer" and ep.turns)
                                                 for ep in eps)

        if cfg.condition == "branch_adv":
            means = defaultdict(list)
            for g, s in zip(groups, scores):
                means[g].append(s)
            cand = [ep for ep, g, s in zip(eps, groups, scores) if s < np.mean(means[g])]
            rng.shuffle(cand)
            chosen, turns = [], []
            for ep in cand:
                t = select_fork_turn(ep, rng)
                if t is not None:
                    chosen.append(ep)
                    turns.append(t)
                if len(chosen) >= cfg.forks_per_update:
                    break
            forks = build_forks(chosen, turns, actor, self.envs, K=cfg.branch_K, R=1, seed=cfg.seed * 104_729 + u,
                                temperature=cfg.temperature) if chosen else []
            for fk in forks:
                a = loo_branch_advantages([s.G for s in fk.siblings])
                rows += [Row(fk.prompt, s.response, float(ak), "branch") for s, ak in zip(fk.siblings, a)]
                steps += sum(s.env_steps for s in fk.siblings)
                stats["actor_tokens"] += self._ntok(s.response for s in fk.siblings)
            stats["forks"] = len(forks)
        return rows, steps, stats

    # ------------------------------------------------------------- decision position (Amendment 5)
    def _dp_setup(self) -> Dict:
        """Decisive L0 training states. Student context: the plain L0 prompt + "<" (how 99.7% of pi_0's L0 responses
        start). cf_distill teacher: frozen pi_0 (all adapters off) with the guidance text in the prompt, + "<";
        its full next-token distribution is computed once (it does not change). cf_label target: the label's tag
        token."""
        from chv.search_episode import build_prompt
        from chv.type_value import GUIDANCE

        if self._dp is not None:
            return self._dp
        cfg, tok = self.cfg, self.pm.tok
        qs = [q for q in self.questions if q.qid in self.cf_labels]
        ids = {t: tok(f"<{t}>", add_special_tokens=False)["input_ids"] for t in ("search", "answer")}
        lt = tok("<", add_special_tokens=False)["input_ids"]
        assert len(lt) == 1 and ids["search"][0] == ids["answer"][0] == lt[0] and ids["search"][1] != ids["answer"][1]
        plain = [build_prompt(q.question, []) for q in qs]
        labels = [self.cf_labels[q.qid] for q in qs]
        dp = {"qids": [q.qid for q in qs], "labels": labels, "prompts": plain, "tid": {t: v[1] for t, v in ids.items()}}
        if cfg.condition == "cf_distill":
            texts = [skill_prompt(p, GUIDANCE[lab if cfg.cf_guidance == "correct" else "search"])
                     for p, lab in zip(plain, labels)]
            dp["teacher_logq"] = self.pm.next_token_logprobs(texts, ["<"] * len(texts), "base").cpu()  # float32: fp16 rounding makes the KL slightly negative
        else:
            dp["target"] = torch.tensor([dp["tid"][lab] for lab in labels])
        self._dp = dp
        if "teacher_logq" in dp:
            (self.out / "dp_teacher.json").write_text(json.dumps(self._dp_summary(dp["teacher_logq"].float())))
        return dp

    def _dp_loss_terms(self, logp: torch.Tensor, idx: List[int]) -> torch.Tensor:
        """Per-state loss: KL(sg[q] || p_theta) over the full vocabulary (cf_distill) or -log p_theta(label tag)."""
        dp = self._dp
        if self.cfg.condition == "cf_distill":
            lq = dp["teacher_logq"][idx].to(logp.device).float()
            return (lq.exp() * (lq - logp)).sum(-1)
        return -logp.gather(-1, dp["target"][idx].to(logp.device)[:, None])[:, 0]

    def _dp_summary(self, logp: torch.Tensor) -> Dict:
        dp = self._dp
        pa, ps = logp[:, dp["tid"]["answer"]].exp(), logp[:, dp["tid"]["search"]].exp()
        rel = (pa / (pa + ps)).cpu().numpy()
        lab = np.array(dp["labels"])
        out = {}
        for t in ("answer", "search"):
            m = lab == t
            out[t] = {"n": int(m.sum()), "p_answer_rel": float(rel[m].mean()) if m.any() else float("nan"),
                      "p_answer_rel_median": float(np.median(rel[m])) if m.any() else float("nan"),
                      "share_answer_gt_half": float((rel[m] > 0.5).mean()) if m.any() else float("nan"),
                      "p_tags": float((pa + ps)[torch.from_numpy(m)].mean()) if m.any() else float("nan")}
        return out

    def _dp_measure(self, per_state: bool = False) -> Dict:
        """No-gradient pass over all decisive states with the current actor: answer-tag probability and the DP loss."""
        dp = self._dp_setup()
        logp = self.pm.next_token_logprobs(dp["prompts"], ["<"] * len(dp["prompts"]), "actor")
        res = self._dp_summary(logp)
        loss = self._dp_loss_terms(logp, list(range(len(dp["prompts"])))).cpu().numpy()
        lab = np.array(dp["labels"])
        for t in ("answer", "search"):
            res[t]["dp_loss"] = float(loss[lab == t].mean()) if (lab == t).any() else float("nan")
        if per_state:
            pa = logp[:, dp["tid"]["answer"]].exp()
            ps = logp[:, dp["tid"]["search"]].exp()
            res["states"] = [{"qid": q, "label": l, "p_answer": float(a), "p_search": float(b)}
                             for q, l, a, b in zip(dp["qids"], dp["labels"], pa.tolist(), ps.tolist())]
        return res

    def _dp_backward(self, chunk: List[int], scale: float) -> float:
        """Backward of scale * mean over ``chunk`` of the DP loss, in micro-batches; returns the chunk mean."""
        pm, dp = self.pm, self._dp
        tot = 0.0
        for k in range(0, len(chunk), pm.micro_batch):
            mu = chunk[k:k + pm.micro_batch]
            logp = pm.next_token_logprobs([dp["prompts"][i] for i in mu], ["<"] * len(mu), "actor", grad=True)
            terms = self._dp_loss_terms(logp, mu)
            (scale * terms.sum() / len(chunk)).backward()
            tot += float(terms.detach().sum())
        return tot / len(chunk)

    # ------------------------------------------------------------------ update
    def _pad(self, seqs: List[torch.Tensor]) -> torch.Tensor:
        L = max(len(s) for s in seqs)
        out = torch.zeros(len(seqs), L, device=seqs[0].device)
        for i, s in enumerate(seqs):
            out[i, :len(s)] = s
        return out

    def update(self, rows: List[Row], u: int) -> Dict[str, float]:
        cfg, pm = self.cfg, self.pm
        self._cur_u = u
        prompts, resps = [r.prompt for r in rows], [r.response for r in rows]
        old = pm.token_logprobs(prompts, resps, "actor")
        ref = pm.token_logprobs(prompts, resps, "base")
        t_idx = [i for i, r in enumerate(rows) if r.teacher_prompt]
        teacher = {}
        if t_idx:
            tl = pm.token_logprobs([rows[i].teacher_prompt for i in t_idx], [resps[i] for i in t_idx], "actor")
            teacher = dict(zip(t_idx, tl))
        diag = self._cf_diag(rows, old, teacher) if cfg.cf_diag and teacher else {}
        if cfg.condition in DP_CONDITIONS:
            diag = {"dp": self._dp_measure()}

        order = list(range(len(rows)))
        random.Random(cfg.seed + u).shuffle(order)
        logs = defaultdict(list)
        pm.model.train()  # gradient checkpointing only runs in train mode; no dropout, so values are unchanged
        try:
            self._minibatch_steps(rows, order, prompts, resps, old, ref, teacher, logs)
        finally:
            pm.model.eval()
        if self.on_update:
            self.on_update(pm)
        out = {k: float(np.mean(v)) for k, v in logs.items() if k != "grad_split"}
        if diag and "dp" in diag:
            out["dp_fit"] = diag["dp"]
        elif diag:
            out["cf_diag"] = diag
        if "grad_split" in logs:
            out["grad_split"] = logs["grad_split"][0]
        return out

    def _cf_diag(self, rows, old, teacher) -> Dict:
        """Delta at the action-type decision token of each guided row (chv/cf_diag.py)."""
        from chv.cf_diag import decision_index, row_diag, summarize_rows
        from chv.type_value import action_type

        lam = self.cfg.cf_lambda if self.cfg.condition == "cf_signed" else 0.0
        return summarize_rows([row_diag((teacher[i] - old[i]).float().cpu().tolist(),
                                        decision_index(self.pm.tok, rows[i].response),
                                        action_type(rows[i].response), rows[i].guide, lam) for i in teacher])

    def _grad_split_dp(self, rows, mb, prompts, resps, old, ref, n_tok, chunk) -> Dict:
        """Gradient norms of the GRPO policy term (A_ep, no KL) on one minibatch and of the DP term on its chunk,
        before the step and before clipping."""
        cfg, pm = self.cfg, self.pm
        params = [p for p in pm.actor_parameters() if p.requires_grad]

        def vec():
            v = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().float()
                           for p in params])
            self.opt.zero_grad(set_to_none=True)
            return v

        self.opt.zero_grad(set_to_none=True)
        for k in range(0, len(mb), pm.micro_batch):
            mu = mb[k:k + pm.micro_batch]
            lp = pm.token_logprobs([prompts[i] for i in mu], [resps[i] for i in mu], "actor", grad=True)
            out = seed_actor_loss(log_prob=self._pad(lp), old_log_prob=self._pad([old[i] for i in mu]),
                                  advantages=self._pad([torch.full_like(x, rows[i].adv) for x, i in zip(lp, mu)]),
                                  response_mask=self._pad([torch.ones_like(x) for x in lp]),
                                  ref_log_prob=self._pad([ref[i] for i in mu]), clip_ratio=cfg.clip_ratio,
                                  kl_coef=0.0, token_weight=sum(len(old[i]) for i in mu) / n_tok)
            out["loss"].backward()
        g = vec()
        self._dp_backward(chunk, cfg.cf_beta)
        a = vec()
        ng, na = float(g.norm()), float(a.norm())
        return {"grpo_norm": ng, "aux_norm": na, "ratio": na / ng if ng > 0 else float("inf"),
                "cos": float(torch.dot(g, a) / (ng * na)) if ng > 0 and na > 0 else float("nan")}

    def _grad_split(self, rows, mb, prompts, resps, old, ref, teacher, n_tok) -> Dict:
        """Gradient of the policy term with A_ep only and with the signed term only, on one minibatch before its
        step (ratio = 1, so the two add up to the policy gradient; no KL). Norms before clipping."""
        cfg, pm = self.cfg, self.pm
        params = [p for p in pm.actor_parameters() if p.requires_grad]
        vecs = {}
        for part in ("grpo", "aux"):
            self.opt.zero_grad(set_to_none=True)
            for k in range(0, len(mb), pm.micro_batch):
                mu = mb[k:k + pm.micro_batch]
                lp = pm.token_logprobs([prompts[i] for i in mu], [resps[i] for i in mu], "actor", grad=True)
                if part == "grpo":
                    advs = self._pad([torch.full_like(x, rows[i].adv) for x, i in zip(lp, mu)])
                else:
                    advs = self._pad([cfg.cf_lambda * (teacher[i] - old[i]).clamp(-1.0, 1.0) if i in teacher
                                      else torch.zeros_like(x) for x, i in zip(lp, mu)])
                out = seed_actor_loss(log_prob=self._pad(lp), old_log_prob=self._pad([old[i] for i in mu]),
                                      advantages=advs, response_mask=self._pad([torch.ones_like(x) for x in lp]),
                                      ref_log_prob=self._pad([ref[i] for i in mu]), clip_ratio=cfg.clip_ratio,
                                      kl_coef=0.0, token_weight=sum(len(old[i]) for i in mu) / n_tok)
                out["loss"].backward()
            vecs[part] = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().float()
                                    for p in params])
        self.opt.zero_grad(set_to_none=True)
        g, a = vecs["grpo"], vecs["aux"]
        ng, na = float(g.norm()), float(a.norm())
        return {"grpo_norm": ng, "aux_norm": na, "ratio": na / ng if ng > 0 else float("inf"),
                "cos": float(torch.dot(g, a) / (ng * na)) if ng > 0 and na > 0 else float("nan"),
                "sum_norm": float((g + a).norm())}

    def _minibatch_steps(self, rows, order, prompts, resps, old, ref, teacher, logs) -> None:
        """One optimizer step per minibatch. Gradients are accumulated over micro-batches of ``pm.micro_batch``
        rows (the graph of a whole minibatch no longer fits once episodes get longer); with token-mean losses the
        accumulated gradient equals the full-minibatch gradient."""
        cfg, pm = self.cfg, self.pm
        n_mb = max(1, min(cfg.minibatches, len(order)))
        dp_chunks = []
        if cfg.condition in DP_CONDITIONS:  # every decisive state once per update, one chunk per minibatch
            st = list(range(len(self._dp_setup()["prompts"])))
            random.Random(cfg.seed * 31 + self._cur_u).shuffle(st)
            dp_chunks = [list(c) for c in np.array_split(st, n_mb)]
        for j, mb in enumerate(np.array_split(order, n_mb)):
            mb = list(mb)
            n_tok = sum(len(old[i]) for i in mb)
            if j == 0 and cfg.cf_diag and cfg.condition == "cf_signed" and teacher:
                logs["grad_split"].append(self._grad_split(rows, mb, prompts, resps, old, ref, teacher, n_tok))
            if j == 0 and cfg.cf_diag and dp_chunks:
                logs["grad_split"].append(self._grad_split_dp(rows, mb, prompts, resps, old, ref, n_tok, dp_chunks[0]))
            n_opd = sum(len(old[i]) for i in mb if i in teacher) if cfg.condition != "cf_signed" else 0
            self.opt.zero_grad(set_to_none=True)
            sums = defaultdict(float)
            for k in range(0, len(mb), pm.micro_batch):
                mu = mb[k:k + pm.micro_batch]
                lp = pm.token_logprobs([prompts[i] for i in mu], [resps[i] for i in mu], "actor", grad=True)
                mask = self._pad([torch.ones_like(x) for x in lp])
                if cfg.condition == "cf_signed":  # token-level signed term on guided rows; no OPD loss
                    advs = self._pad([rows[i].adv + cfg.cf_lambda * (teacher[i] - old[i]).clamp(-1.0, 1.0)
                                      if i in teacher else torch.full_like(x, rows[i].adv) for x, i in zip(lp, mu)])
                else:
                    advs = self._pad([torch.full_like(x, rows[i].adv) for x, i in zip(lp, mu)])
                teacher_lp = opd_mask = None
                m_opd = sum(len(old[i]) for i in mu if i in teacher) if cfg.condition != "cf_signed" else 0
                if m_opd:
                    teacher_lp = self._pad([teacher.get(i, old[i]) for i in mu])
                    opd_mask = torch.tensor([float(i in teacher) for i in mu], device=mask.device)
                tw = sum(len(old[i]) for i in mu) / n_tok
                ow = m_opd / n_opd if n_opd else 0.0
                out = seed_actor_loss(log_prob=self._pad(lp), old_log_prob=self._pad([old[i] for i in mu]),
                                      advantages=advs, response_mask=mask, ref_log_prob=self._pad([ref[i] for i in mu]),
                                      teacher_log_prob=teacher_lp, opd_mask=opd_mask, clip_ratio=cfg.clip_ratio,
                                      opd_coef=cfg.opd_coef, opd_gate_beta=cfg.opd_gate_beta, kl_coef=cfg.kl_coef,
                                      token_weight=tw, opd_weight=ow)
                out["loss"].backward()
                sums["loss"] += float(out["loss"])
                sums["pg_loss"] += tw * float(out["pg_loss"])
                sums["kl"] += tw * float(out["kl"])
                sums["opd_loss"] += ow * float(out["opd_loss"])
            if dp_chunks and dp_chunks[j]:
                sums["dp_loss"] += self._dp_backward(dp_chunks[j], cfg.cf_beta)
            gn = torch.nn.utils.clip_grad_norm_(pm.actor_parameters(), cfg.grad_clip)
            self.opt.step()
            sums["grad_norm"] = float(gn)
            for k, v in sums.items():
                logs[k].append(v)

    def step(self, u: int) -> Dict:
        t0 = time.time()
        rows, steps, stats = self.collect(u)
        self.env_steps += steps
        losses = self.update(rows, u)
        log = {"update": u, "env_steps": self.env_steps, "rows": len(rows),
               "branch_rows": sum(r.kind == "branch" for r in rows),
               "teacher_rows": sum(bool(r.teacher_prompt) for r in rows), **stats, **losses,
               "seconds": time.time() - t0}
        with (self.out / "log.jsonl").open("a") as f:
            f.write(json.dumps(log) + "\n")
        return log

    def train(self) -> None:
        state = load_checkpoint(str(self.out), self.pm.model, "actor", self.opt)
        start = 0
        if not state and (self.out / "log.jsonl").exists():  # a crashed attempt before the first checkpoint
            (self.out / "log.jsonl").rename(self.out / f"log.discarded.{int(time.time())}.jsonl")
        if state:
            start, self.env_steps = state["next_update"], state["env_steps"]
            log = self.out / "log.jsonl"
            if log.exists():  # drop updates logged after the checkpoint (they are recomputed)
                lines = log.read_text().splitlines()
                log.write_text("".join(l + "\n" for l in lines if json.loads(l)["update"] < start))
            if self.on_update:
                self.on_update(self.pm)  # push the restored actor to the sampler
        for u in range(start, self.cfg.updates):
            if self.cfg.env_step_cap and self.env_steps >= self.cfg.env_step_cap:
                break
            self.step(u)
            if (u + 1) % self.cfg.save_every == 0:
                self.pm.model.save_pretrained(str(self.out / f"update_{u + 1}"), selected_adapters=["actor"])
            if (u + 1) % self.cfg.ckpt_every == 0:
                save_checkpoint(str(self.out), self.pm.model, "actor", self.opt,
                                {"next_update": u + 1, "env_steps": self.env_steps})
        self.pm.model.save_pretrained(str(self.out / "final"), selected_adapters=["actor"])
        if self.cfg.condition in DP_CONDITIONS:  # training-state fit after the last update
            (self.out / "dp_fit_final.json").write_text(json.dumps(self._dp_measure(per_state=True)))
        (self.out / "DONE").write_text(json.dumps({"env_steps": self.env_steps}))
