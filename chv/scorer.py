"""Skill-induced log-likelihood shift computed by a fixed scorer (the frozen warm start pi_0).

Delta_s(h, a) = mean over the action's query/answer tokens of
    log pi_0(token | H(h, s), prefix) - log pi_0(token | h, prefix),
where H inserts the skill exactly as SEED's teacher prompt does
(``seed.prompting.build_augmented_observation_text``) and the model input is a single user
message with the chat template, as in SEED's rollout loop.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from seed.prompting import build_augmented_observation_text

_SPAN_RE = (re.compile(r"<search>(.*?)</search>", re.I | re.S), re.compile(r"<answer>(.*?)</answer>", re.I | re.S))


def scored_span(response: str) -> Optional[Tuple[int, int]]:
    """Character span of the query or answer content, following SEED's action projection order."""
    trimmed = response
    if "</search>" in response:
        trimmed = response.split("</search>", 1)[0] + "</search>"
    elif "</answer>" in response:
        trimmed = response.split("</answer>", 1)[0] + "</answer>"
    for pat in _SPAN_RE:
        m = pat.search(trimmed)
        if m:
            return m.start(1), m.end(1)
    return None


def skill_prompt(observation: str, skill: str) -> str:
    return build_augmented_observation_text(observation=observation, episode_skill=skill)


class DeltaScorer:
    def __init__(self, model, tokenizer, chat_template_kwargs: Optional[Dict] = None, batch_size: int = 8,
                 span_only: bool = True):
        """``span_only=False`` scores every response token (SEED's likelihood-gain baseline does this)."""
        self.model = model.eval()
        self.span_only = span_only
        self.tok = tokenizer
        self.kw = {"enable_thinking": False} if chat_template_kwargs is None else chat_template_kwargs
        self.batch_size = batch_size

    def _prompt_ids(self, observation: str) -> List[int]:
        text = self.tok.apply_chat_template([{"role": "user", "content": observation}], add_generation_prompt=True,
                                            tokenize=False, **self.kw)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _response_ids_and_mask(self, response: str) -> Tuple[List[int], List[bool], bool]:
        enc = self.tok(response, add_special_tokens=False, return_offsets_mapping=True)
        if not self.span_only:
            return enc["input_ids"], [True] * len(enc["input_ids"]), True
        span = scored_span(response)
        if span is None:  # invalid action: fall back to all response tokens
            return enc["input_ids"], [True] * len(enc["input_ids"]), False
        s, e = span
        mask = [(a < e and b > s) for a, b in enc["offset_mapping"]]
        if not any(mask):
            mask = [True] * len(mask)
        return enc["input_ids"], mask, True

    @torch.no_grad()
    def mean_logprobs(self, observations: Sequence[str], responses: Sequence[str]) -> np.ndarray:
        """Mean log-prob of each response's scored tokens given its observation."""
        out = []
        dev = next(self.model.parameters()).device
        items = []
        for obs, resp in zip(observations, responses):
            p = self._prompt_ids(obs)
            r, m, _ = self._response_ids_and_mask(resp)
            items.append((p, r, m))
        for i in range(0, len(items), self.batch_size):
            chunk = items[i:i + self.batch_size]
            seqs = [p + r for p, r, _ in chunk]
            L = max(len(s) for s in seqs)
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
            ids = torch.full((len(seqs), L), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for j, s in enumerate(seqs):  # right padding
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            logits = self.model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()
            logp = torch.log_softmax(logits[:, :-1], dim=-1)
            tgt = ids[:, 1:].to(dev)
            tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            for j, (p, r, m) in enumerate(chunk):
                pos = np.arange(len(p) - 1, len(p) - 1 + len(r))  # predicting response tokens
                out.append(float(tok_lp[j, pos][np.asarray(m)].mean()))
        return np.asarray(out)

    def deltas(self, observation: str, responses: Sequence[str], skill: str, base: Optional[np.ndarray] = None) -> np.ndarray:
        """Delta_s for every sibling response at one fork state.

        ``base`` (the skill-free log-probs) does not depend on the skill; pass it to reuse it
        across writers and skills.
        """
        if base is None:
            base = self.mean_logprobs([observation] * len(responses), responses)
        with_skill = self.mean_logprobs([skill_prompt(observation, skill)] * len(responses), responses)
        return with_skill - base
