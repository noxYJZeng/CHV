"""Actor / writer / pi_0 views of one PEFT model, plus samplers.

The base weights are pi_0 (the warm start). Adapter "actor" is the trainable policy; optional
adapter "writer" is the frozen Stage-1 CHV writer. ``which`` selects the view:
  "actor"  -> pi_0 + actor LoRA      (current policy)
  "writer" -> pi_0 + writer LoRA     (frozen CHV writer)
  "base"   -> pi_0, all adapters off (frozen SFT writer, KL reference)
"""

from __future__ import annotations

import contextlib
import os
from typing import Dict, List, Optional, Sequence

import torch

from chv.logprobs import next_token_logprobs, response_logprobs
from chv.tokens import POLICY_MAX_PROMPT_TOKENS, WRITER_MAX_PROMPT_TOKENS, chat_prompt_ids

DEFAULT_MAX_TOKENS = 512


class PolicyModel:
    def __init__(self, peft_model, tokenizer, chat_template_kwargs: Optional[Dict] = None, micro_batch: int = 8):
        self.model, self.tok = peft_model, tokenizer
        self.kw = {"enable_thinking": False} if chat_template_kwargs is None else chat_template_kwargs
        self.micro_batch = micro_batch
        self.model.set_adapter("actor")

    @property
    def has_writer(self) -> bool:
        return "writer" in self.model.peft_config

    def actor_parameters(self):
        return [p for n, p in self.model.named_parameters() if ".actor." in n]

    @contextlib.contextmanager
    def use(self, which: str):
        if which == "base":
            with self.model.disable_adapter():
                yield
            return
        if which not in ("actor", "writer"):
            raise ValueError(which)
        self.model.set_adapter(which)
        try:
            yield
        finally:
            self.model.set_adapter("actor")
            for n, p in self.model.named_parameters():  # set_adapter may flip requires_grad; keep writer frozen
                if ".writer." in n:
                    p.requires_grad_(False)

    # ------------------------------------------------------------------ tokens
    def prompt_ids(self, observation: str, max_tokens: Optional[int] = POLICY_MAX_PROMPT_TOKENS) -> List[int]:
        return chat_prompt_ids(self.tok, observation, max_tokens, self.kw)

    def response_ids(self, response: str) -> List[int]:
        ids = self.tok(response, add_special_tokens=False)["input_ids"]
        return ids + [self.tok.eos_token_id]  # sampled responses end with EOS

    def token_logprobs(self, prompts: Sequence[str], responses: Sequence[str], which: str,
                       grad: bool = False) -> List[torch.Tensor]:
        """Per-token log-probs of each response given its prompt under the selected view."""
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        out: List[torch.Tensor] = []
        ctx = contextlib.nullcontext() if grad else torch.no_grad()
        with ctx, self.use(which):
            for i in range(0, len(prompts), self.micro_batch):
                ps = [self.prompt_ids(p) for p in prompts[i:i + self.micro_batch]]
                rs = [self.response_ids(r) for r in responses[i:i + self.micro_batch]]
                out += response_logprobs(self.model, ps, rs, pad)
        return out

    def next_token_logprobs(self, prompts: Sequence[str], partials: Sequence[str], which: str,
                            grad: bool = False) -> torch.Tensor:
        """Next-token log-distribution (B x V) after each prompt's chat template plus the partial response."""
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        out = []
        ctx = contextlib.nullcontext() if grad else torch.no_grad()
        with ctx, self.use(which):
            for i in range(0, len(prompts), self.micro_batch):
                seqs = [self.prompt_ids(p) + self.tok(q, add_special_tokens=False)["input_ids"]
                        for p, q in zip(prompts[i:i + self.micro_batch], partials[i:i + self.micro_batch])]
                out.append(next_token_logprobs(self.model, seqs, pad))
        return torch.cat(out)


class HFSampler:
    """Policy-protocol sampler on top of PolicyModel (CPU tests, small runs)."""

    def __init__(self, pm: PolicyModel, which: str, max_new_tokens: int = DEFAULT_MAX_TOKENS):
        self.pm, self.which, self.max_new_tokens = pm, which, max_new_tokens

    @torch.no_grad()
    def generate(self, prompts, n=1, temperature=1.0, seed=None, max_prompt_tokens=POLICY_MAX_PROMPT_TOKENS):
        tok = self.pm.tok
        dev = next(self.pm.model.parameters()).device
        if seed is not None:
            torch.manual_seed(seed)
        out = []
        with self.pm.use(self.which):
            for p in prompts:
                ids = torch.tensor([self.pm.prompt_ids(p, max_prompt_tokens)], device=dev)
                kwargs = dict(do_sample=temperature > 0, max_new_tokens=self.max_new_tokens, num_return_sequences=n,
                              pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
                if temperature > 0:
                    kwargs.update(temperature=temperature, top_p=1.0)
                gen = self.pm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
                out.append([tok.decode(g[ids.shape[1]:], skip_special_tokens=True) for g in gen])
        return out


class VLLMSamplers:
    """vLLM views for GPU runs: base pi_0, the frozen writer LoRA, and the actor LoRA synced each update."""

    def __init__(self, base_model: str, writer_lora: Optional[str], sync_dir: str, max_tokens: int = DEFAULT_MAX_TOKENS,
                 gpu_memory_utilization: Optional[float] = None, max_lora_rank: int = 64):
        from chv.policy_vllm import VLLMPolicy

        self.policy = VLLMPolicy(base_model, max_tokens=max_tokens, enable_lora=True, max_lora_rank=max_lora_rank,
                                 gpu_memory_utilization=gpu_memory_utilization)
        self.writer_lora, self.sync_dir, self.actor_path = writer_lora, sync_dir, None
        self.version = 0

    def sync_actor(self, pm: PolicyModel) -> None:
        import shutil

        old = f"{self.sync_dir}/actor_v{self.version}" if self.version else None
        self.version += 1
        path = f"{self.sync_dir}/actor_v{self.version}"
        pm.model.save_pretrained(path, selected_adapters=["actor"])
        self.actor_path = f"{path}/actor" if os.path.isdir(f"{path}/actor") else path  # PEFT nests named adapters
        if old:  # keep one synced copy on disk
            shutil.rmtree(old, ignore_errors=True)

    def view(self, which: str):
        outer = self
        lora = {"actor": lambda: outer.actor_path, "writer": lambda: outer.writer_lora, "base": lambda: None}[which]

        class _View:
            def generate(self, prompts, n=1, temperature=1.0, seed=None, max_prompt_tokens=POLICY_MAX_PROMPT_TOKENS):
                return outer.policy.generate(prompts, n=n, temperature=temperature, seed=seed, lora_path=lora(),
                                             lora_id=outer.version if which == "actor" else 10_000,
                                             max_prompt_tokens=max_prompt_tokens)

        return _View()
