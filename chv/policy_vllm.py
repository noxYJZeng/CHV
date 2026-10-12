"""vLLM-backed sampling for the frozen warm start pi_0 and the LoRA writer."""

from __future__ import annotations

from typing import List, Optional

DEFAULT_MAX_TOKENS = 512  # SEED's data.max_response_length for search


class VLLMPolicy:
    def __init__(self, model_path: str, max_tokens: int = DEFAULT_MAX_TOKENS, enable_lora: bool = False,
                 max_lora_rank: int = 16, gpu_memory_utilization: Optional[float] = None, tensor_parallel_size: int = 1,
                 max_model_len: int = 8192):
        import os

        from vllm import LLM

        if gpu_memory_utilization is None:  # the in-job retriever shares the GPU (E5 index ~33 GB in fp16)
            gpu_memory_utilization = float(os.environ.get("CHV_VLLM_GPU_UTIL", "0.85"))

        self.llm = LLM(model=model_path, enable_lora=enable_lora, max_lora_rank=max_lora_rank,
                       gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tensor_parallel_size,
                       max_model_len=max_model_len, enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()
        self.max_tokens = max_tokens

    def _chat(self, text: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)

    def generate(self, prompts: List[str], n: int = 1, temperature: float = 1.0, seed: Optional[int] = None,
                 lora_path: Optional[str] = None, max_tokens: Optional[int] = None,
                 lora_id: int = 1) -> List[List[str]]:
        """``n`` samples per prompt. Each request gets its own seed (seed + index) so that identical
        prompts, e.g. the R continuations of one sibling, still produce independent samples."""
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        params = [SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_tokens or self.max_tokens,
                                 seed=None if seed is None else seed * 1_000_003 + i) for i in range(len(prompts))]
        lora = LoRARequest(f"lora{lora_id}", lora_id, lora_path) if lora_path else None
        outs = self.llm.generate([self._chat(p) for p in prompts], params, lora_request=lora, use_tqdm=False)
        return [[c.text for c in o.outputs] for o in outs]
