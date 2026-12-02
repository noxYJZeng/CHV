"""vLLM-backed sampling for the frozen warm start pi_0 and the LoRA writer."""

from __future__ import annotations

from typing import List, Optional

from chv.tokens import POLICY_MAX_PROMPT_TOKENS, chat_prompt_ids

DEFAULT_MAX_TOKENS = 512  # SEED's data.max_response_length for search


class VLLMPolicy:
    def __init__(self, model_path: str, max_tokens: int = DEFAULT_MAX_TOKENS, enable_lora: bool = False,
                 max_lora_rank: int = 64, gpu_memory_utilization: Optional[float] = None, tensor_parallel_size: int = 1,
                 max_model_len: int = 20480):  # writer prompts up to 16384 + generation
        import os

        from vllm import LLM

        if gpu_memory_utilization is None:  # the in-job retriever shares the GPU (E5 index ~33 GB in fp16)
            gpu_memory_utilization = float(os.environ.get("CHV_VLLM_GPU_UTIL", "0.85"))

        self.llm = LLM(model=model_path, enable_lora=enable_lora, max_lora_rank=max_lora_rank,
                       gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tensor_parallel_size,
                       max_model_len=max_model_len, enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()
        self.max_tokens = max_tokens
        self.truncated = 0  # number of prompts left-truncated so far
        self._lora_paths = {}  # LoRA id -> path

    def _lora_id(self, lora_path: str, lora_id: Optional[int]) -> int:
        """vLLM caches adapters by integer id, so one id must never serve two paths. Without an explicit id, each
        path gets its own (from 1,000,000 up). An explicit id reused for another path is an error."""
        paths = self.__dict__.setdefault("_lora_paths", {})
        if lora_id is None:
            for k, v in paths.items():
                if v == lora_path and k >= 1_000_000:
                    return k
            lora_id = 1_000_000 + sum(k >= 1_000_000 for k in paths)
        if paths.setdefault(lora_id, lora_path) != lora_path:
            raise ValueError(f"LoRA id {lora_id} already serves {paths[lora_id]}, not {lora_path}")
        return lora_id

    def generate(self, prompts: List[str], n: int = 1, temperature: float = 1.0, seed: Optional[int] = None,
                 lora_path: Optional[str] = None, max_tokens: Optional[int] = None,
                 lora_id: Optional[int] = None, max_prompt_tokens: Optional[int] = POLICY_MAX_PROMPT_TOKENS,
                 seeds: Optional[List[int]] = None, return_ids: bool = False) -> List[List]:
        """``n`` samples per prompt. Each request gets its own seed (seed + index) so that identical
        prompts, e.g. the R continuations of one sibling, still produce independent samples. Prompts are
        left-truncated to ``max_prompt_tokens`` as in SEED (policy 4096; pass WRITER_MAX_PROMPT_TOKENS for writers).
        ``seeds`` (one per prompt) replaces the seed + index scheme. ``return_ids`` returns
        {"text", "ids"} dicts (the sampled token ids) instead of texts."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError("one seed per prompt")
        req = [seeds[i] if seeds is not None else (None if seed is None else seed * 1_000_003 + i)
               for i in range(len(prompts))]
        params = [SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens or self.max_tokens,
                                 seed=req[i]) for i in range(len(prompts))]
        if lora_path:
            lora_id = self._lora_id(lora_path, lora_id)
        lora = LoRARequest(f"lora{lora_id}", lora_id, lora_path) if lora_path else None
        ids = [chat_prompt_ids(self.tok, p, None) for p in prompts]
        if max_prompt_tokens:
            self.truncated += sum(len(x) > max_prompt_tokens for x in ids)
            ids = [x[-max_prompt_tokens:] for x in ids]
        outs = self.llm.generate([{"prompt_token_ids": x} for x in ids], params, lora_request=lora, use_tqdm=False)
        if return_ids:
            return [[{"text": c.text, "ids": list(c.token_ids)} for c in o.outputs] for o in outs]
        return [[c.text for c in o.outputs] for o in outs]

    def generate_partial(self, prompts: List[str], partials: List[str], stops: List[str], temperature: float = 1.0,
                         seed: Optional[int] = None, lora_path: Optional[str] = None, lora_id: Optional[int] = None,
                         max_prompt_tokens: Optional[int] = POLICY_MAX_PROMPT_TOKENS) -> List[str]:
        """Continue each assistant response from ``partials[i]`` (already generated text) up to and including
        ``stops[i]``; returns only the new text. Not used by the main experiment (type-forced resampling, branch stage2)."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        params = [SamplingParams(n=1, temperature=temperature, top_p=1.0, max_tokens=self.max_tokens, stop=[s],
                                 include_stop_str_in_output=True,
                                 seed=None if seed is None else seed * 1_000_003 + i) for i, s in enumerate(stops)]
        if lora_path:
            lora_id = self._lora_id(lora_path, lora_id)
        lora = LoRARequest(f"lora{lora_id}", lora_id, lora_path) if lora_path else None
        ids = []
        for p, part in zip(prompts, partials):
            x = chat_prompt_ids(self.tok, p, None)
            if max_prompt_tokens:
                x = x[-max_prompt_tokens:]
            ids.append(x + self.tok(part, add_special_tokens=False)["input_ids"])
        outs = self.llm.generate([{"prompt_token_ids": x} for x in ids], params, lora_request=lora, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    def last_token_logprobs(self, sequences: List[List[int]], lora_path: Optional[str] = None,
                            lora_id: Optional[int] = None) -> List[float]:
        """log p(last token | all earlier tokens) for each full token sequence (prompt + partial response + the
        candidate token), from vLLM's prompt log-probs. No truncation: callers pass complete sequences."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        if lora_path:
            lora_id = self._lora_id(lora_path, lora_id)
        lora = LoRARequest(f"lora{lora_id}", lora_id, lora_path) if lora_path else None
        params = SamplingParams(n=1, temperature=0.0, max_tokens=1, prompt_logprobs=0)
        outs = self.llm.generate([{"prompt_token_ids": x} for x in sequences], params, lora_request=lora, use_tqdm=False)
        return [float(o.prompt_logprobs[-1][x[-1]].logprob) for o, x in zip(outs, sequences)]

