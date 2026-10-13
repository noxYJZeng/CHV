"""Prompt token limits shared by vLLM sampling and HF log-prob computation.

SEED truncates every step prompt to ``data.max_prompt_length = 4096`` tokens from the left
(``data.truncation = left`` in its search recipe); the same rule is applied here everywhere a policy
prompt is tokenized, so sampling, scoring and training see identical inputs. Writer prompts carry a
whole trajectory and get SEED's analysis context length (16384) instead.
"""

from __future__ import annotations

from typing import Dict, List, Optional

POLICY_MAX_PROMPT_TOKENS = 4096
WRITER_MAX_PROMPT_TOKENS = 16384


def chat_prompt_ids(tok, text: str, max_tokens: Optional[int], chat_kwargs: Optional[Dict] = None) -> List[int]:
    """Chat-templated user prompt as token ids, left-truncated to ``max_tokens`` (None = no limit)."""
    kw = {"enable_thinking": False} if chat_kwargs is None else chat_kwargs
    s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **kw)
    ids = tok(s, add_special_tokens=False)["input_ids"]
    return ids[-max_tokens:] if max_tokens and len(ids) > max_tokens else ids
