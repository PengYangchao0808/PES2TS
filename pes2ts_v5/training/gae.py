"""Generalised advantage estimation for variable-length padded RP-RL batches.

Four termination cases (hand-calculated in ``tests/v5/test_rp_gae.py``):

* **terminated** at ``t`` (MDP end): no bootstrap, ``delta_t = r_t - V_t``;
* **truncated** at ``t`` (external cut): bootstrap with ``V(s_T)`` from
  ``bootstrap_values`` (or censor, i.e. no bootstrap, when
  ``bootstrap_truncated=False``);
* **padding** (``mask=False``): contributes nothing and is left at zero;
* **running** (neither): standard ``delta_t = r_t + gamma V_{t+1} - V_t``.

Advantage: ``A_t = delta_t + gamma lam (1 - done_t) A_{t+1}``.
"""

from __future__ import annotations

import torch


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, terminated: torch.Tensor,
                truncated: torch.Tensor, *, gamma: float = 1.0, lam: float = 0.95,
                bootstrap_values: torch.Tensor | None = None,
                bootstrap_truncated: bool = True,
                mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(advantages, returns)`` with the shape of ``rewards`` ``[B,T]``."""
    if not (rewards.shape == values.shape == terminated.shape == truncated.shape) or rewards.ndim != 2:
        raise ValueError("rewards/values/terminated/truncated must share shape [B,T]")
    terminated, truncated = terminated.bool(), truncated.bool()
    if bool((terminated & truncated).any()):
        raise ValueError("terminated and truncated are mutually exclusive")
    b, t_len = rewards.shape
    valid = torch.ones_like(rewards, dtype=torch.bool) if mask is None else mask.bool()
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros(b, dtype=rewards.dtype)
    for t in range(t_len - 1, -1, -1):
        term, trunc, ok = terminated[:, t], truncated[:, t], valid[:, t]
        next_value = torch.zeros(b, dtype=rewards.dtype)
        if t + 1 < t_len:
            next_value = torch.where(valid[:, t + 1], values[:, t + 1], next_value)
        if bootstrap_values is not None:
            boot = bootstrap_values.to(rewards.dtype).reshape(b)
            next_value = torch.where(trunc, boot, next_value)
        non_terminal = ~(term | (trunc if not bootstrap_truncated else torch.zeros_like(trunc)))
        delta = rewards[:, t] + gamma * next_value * non_terminal.to(rewards.dtype) - values[:, t]
        last_adv = torch.where(ok, delta + gamma * lam * non_terminal.to(rewards.dtype) * last_adv,
                               torch.zeros_like(last_adv))
        advantages[:, t] = torch.where(ok, last_adv, torch.zeros_like(last_adv))
    returns = torch.where(valid, advantages + values, torch.zeros_like(advantages))
    return advantages, returns


__all__ = ["compute_gae"]
