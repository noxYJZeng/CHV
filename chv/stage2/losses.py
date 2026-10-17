"""Actor loss built from SEED's own implementations (verl/trainer/ppo/core_algos.py)."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from verl.trainer.ppo.core_algos import agg_loss, compute_opd_loss, compute_policy_loss, kl_penalty


def seed_actor_loss(
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    ref_log_prob: torch.Tensor,
    teacher_log_prob: Optional[torch.Tensor] = None,
    opd_mask: Optional[torch.Tensor] = None,
    clip_ratio: float = 0.2,
    opd_coef: float = 0.01,
    opd_gate_beta: float = 5.0,
    kl_coef: float = 0.001,
    kl_type: str = "low_var_kl",
    loss_agg_mode: str = "token-mean",
    token_weight: float = 1.0,
    opd_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """PPO-clip policy loss + opd_coef * gated OPD loss + kl_coef * KL(pi || pi_0), as in SEED's dp_actor.

    Gradient accumulation over micro-batches: with token-mean aggregation, the minibatch loss equals the sum
    over micro-batches of ``token_weight`` (micro / minibatch response tokens) times the policy and KL terms
    plus ``opd_weight`` (micro / minibatch OPD tokens) times the OPD term."""
    out = compute_policy_loss(old_log_prob=old_log_prob, log_prob=log_prob, advantages=advantages,
                              response_mask=response_mask, cliprange=clip_ratio, loss_agg_mode=loss_agg_mode)
    pg_loss = out[0]
    opd = log_prob.new_tensor(0.0)
    if teacher_log_prob is not None and opd_coef > 0:
        opd = compute_opd_loss(log_prob=log_prob, teacher_log_prob=teacher_log_prob, response_mask=response_mask,
                               opd_step_mask=opd_mask, gate_beta=opd_gate_beta, loss_agg_mode=loss_agg_mode)[0]
    kl = agg_loss(kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=kl_type), response_mask,
                  loss_agg_mode)
    loss = token_weight * (pg_loss + kl_coef * kl) + opd_weight * opd_coef * opd
    return {"loss": loss, "pg_loss": pg_loss.detach(), "opd_loss": opd.detach(), "kl": kl.detach()}
