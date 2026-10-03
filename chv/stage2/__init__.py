"""Stage 2 (conditional): policy training under a fixed recipe with different skill sources.

Conditions (``Stage2Config.condition``):
  seed_sync   synchronous SEED: the current policy writes the skills (CHV writer prompt)
  frozen_sft  the frozen warm start pi_0 writes the skills (controls for freezing)
  frozen_chv  pi_0 + the frozen Stage-1 CHV writer LoRA writes the skills
  branch_adv  no OPD; same-state sibling returns enter the policy loss as advantages (BPO-style)
  grpo        no OPD, no branches (reference)

Every condition shares the actor initialization (pi_0 + a fresh LoRA "actor" adapter), sampling,
SEED's loss functions (PPO clip, confidence-gated OPD, low-variance KL to pi_0), and a common
environment-step cap that counts auxiliary branch continuations.
"""
