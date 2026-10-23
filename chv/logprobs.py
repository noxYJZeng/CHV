"""Memory-lean per-token log-probs of response tokens.

A plain ``model(input_ids).logits`` materializes B x L x V logits (V ~ 151k for Qwen3); in float32 a
batch of 8 prompts of a few thousand tokens needs > 20 GB, which ran an H100 out of memory next to vLLM.
Here only the decoder runs on the full sequence; the output layer is applied to the response positions
alone. The result is identical to slicing the full logits.
"""

from __future__ import annotations

from typing import List, Sequence

import torch


def _parts(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model  # PEFT -> LoRA-injected model
    return base.get_decoder(), base.get_output_embeddings()


def response_logprobs(model, prompts: Sequence[List[int]], responses: Sequence[List[int]], pad_id: int) -> List[torch.Tensor]:
    """log p(response token | prefix) for each (prompt ids, response ids) pair, as 1-D tensors.

    Runs one right-padded forward pass for the whole batch; gradients flow if enabled by the caller.
    """
    decoder, head = _parts(model)
    dev = next(model.parameters()).device
    L = max(len(p) + len(r) for p, r in zip(prompts, responses))
    ids = torch.full((len(prompts), L), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((len(prompts), L), dtype=torch.long, device=dev)
    rows, cols, tgts, sizes = [], [], [], []
    for j, (p, r) in enumerate(zip(prompts, responses)):
        ids[j, :len(p) + len(r)] = torch.tensor(list(p) + list(r), device=dev)
        att[j, :len(p) + len(r)] = 1
        rows += [j] * len(r)
        cols += list(range(len(p) - 1, len(p) - 1 + len(r)))  # position t predicts token t + 1
        tgts += list(r)
        sizes.append(len(r))
    hidden = decoder(input_ids=ids, attention_mask=att).last_hidden_state
    sel = hidden[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]
    logp = torch.log_softmax(head(sel).float(), dim=-1)
    tok = logp.gather(-1, torch.tensor(tgts, device=dev)[:, None])[:, 0]
    return list(torch.split(tok, sizes))


def next_token_logprobs(model, seqs: Sequence[List[int]], pad_id: int) -> torch.Tensor:
    """Full next-token log-distribution after each sequence: a B x V float32 tensor (output layer applied to
    the last position only). Gradients flow if enabled by the caller."""
    decoder, head = _parts(model)
    dev = next(model.parameters()).device
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(list(s), device=dev)
        att[j, :len(s)] = 1
    hidden = decoder(input_ids=ids, attention_mask=att).last_hidden_state
    last = hidden[torch.arange(len(seqs), device=dev), torch.tensor([len(s) - 1 for s in seqs], device=dev)]
    return torch.log_softmax(head(last).float(), dim=-1)
