"""PPO loss for RP-RL (frozen signature ``ppo_loss(batch, *, new_policy, values, config)``).

Ratio = ``exp(new_logp - old_logp)`` on the *same raw sampled action* and
the same active mask; non-finite log-probs / ratios are a typed
:class:`RPLossError` (never clamped).  The KL term is the closed form
``KL(anchor || current)`` of two diagonal Gaussians with the fixed std (the
anchor log-probs are stored in the batch).  The flow term is a Huber loss of
the current mean against the teacher target, normalised by ``1/(K d0^2)``
(``K`` = active atoms) and active only where a teacher target exists.
No backward pass happens here: the Integrator runs ``breakdown.loss``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F

from pes2ts_core.contracts.core import TypedContractError
from pes2ts_v5.data.rp_batch import RPOnPolicyBatch
from pes2ts_v5.models.rp_rl.distribution import masked_gaussian_kl

LOSS_SCHEMA: Final[str] = "pes2ts_rp_ppo_loss_v1"


class RPLossError(TypedContractError, RuntimeError):
    """Typed abort of a PPO loss evaluation (``code`` / ``detail``)."""


@dataclass(frozen=True, slots=True)
class RPLossBreakdown:
    """Total loss tensor + named scalar statistics (all detached floats)."""

    loss: torch.Tensor
    policy_loss: torch.Tensor
    value_loss: torch.Tensor
    kl_loss: torch.Tensor
    entropy: torch.Tensor
    flow_loss: torch.Tensor
    approx_kl: float
    clip_frac: float
    ratio_mean: float
    ratio_min: float
    ratio_max: float
    kl_mean: float
    n_valid: int
    bc_loss: float = 0.0

    def stats(self) -> dict[str, float | int]:
        return {"policy_loss": float(self.policy_loss), "value_loss": float(self.value_loss),
                "kl_loss": float(self.kl_loss), "entropy": float(self.entropy),
                "flow_loss": float(self.flow_loss), "approx_kl": self.approx_kl,
                "clip_frac": self.clip_frac, "ratio_mean": self.ratio_mean, "ratio_min": self.ratio_min,
                "ratio_max": self.ratio_max, "kl_mean": self.kl_mean, "n_valid": self.n_valid,
                "bc_loss": self.bc_loss}


def _checked(x: torch.Tensor, shape: torch.Size, name: str) -> torch.Tensor:
    x = x.to(torch.float32).reshape(shape)
    if not bool(torch.all(torch.isfinite(x))):
        raise RPLossError("NONFINITE_INPUT", f"{name} has non-finite entries")
    return x


def ppo_loss(batch: RPOnPolicyBatch, *, new_policy, values: torch.Tensor, config) -> RPLossBreakdown:
    """Frozen signature; ``new_policy.log_prob`` / ``.mean`` follow the batch shape."""
    if batch.role != "ppo":
        raise RPLossError("ROLE_REJECTED", f"ppo_loss refuses role {batch.role!r}")
    if config.gamma != 1.0:
        raise RPLossError("GAMMA_UNSUPPORTED", "RP-RL PPO requires gamma == 1.0")
    shape = batch.mask.shape
    mask = batch.mask
    n_valid = int(mask.sum())
    if n_valid == 0:
        raise RPLossError("BATCH_EMPTY", "no valid transitions")
    new_logp = _checked(new_policy.log_prob, shape, "new_log_prob")
    values = _checked(values, shape, "values")
    old_logp = torch.where(mask, batch.old_log_prob, torch.zeros_like(batch.old_log_prob))
    if not bool(torch.all(torch.isfinite(old_logp[mask]))):
        raise RPLossError("NONFINITE_INPUT", "old_log_prob has non-finite entries")
    log_ratio = (new_logp - old_logp) * mask
    if not bool(torch.all(torch.isfinite(log_ratio))):
        raise RPLossError("NONFINITE_LOG_RATIO", "log(new/old) is non-finite")
    ratio = torch.exp(log_ratio) * mask
    if not bool(torch.all(torch.isfinite(ratio))):
        raise RPLossError("RATIO_OVERFLOW", "exp(log ratio) overflowed")
    adv = batch.advantages * mask
    if getattr(config, "normalise_advantage", True):
        # batch-wide moments: a per-minibatch normalisation would zero every
        # single-sample minibatch (actor zero-update, V7.0 P0)
        adv_mean, adv_std = batch.advantage_statistics()
        adv = (adv - adv_mean * mask) / (adv_std + 1e-8) * mask
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - config.clip, 1.0 + config.clip) * adv
    surr = -torch.minimum(unclipped, clipped) * mask
    policy_loss = surr.sum() / n_valid
    if getattr(config, "clip_value", True):
        v_clip = batch.old_values + torch.clamp(values - batch.old_values, -config.clip, config.clip)
        value_err = torch.maximum((values - batch.returns) ** 2, (v_clip - batch.returns) ** 2)
    else:
        value_err = (values - batch.returns) ** 2
    value_loss = 0.5 * (value_err * mask).sum() / n_valid
    comp = batch.component_mask.unsqueeze(1).expand(-1, shape[1], -1, -1)
    mean_new = _checked(new_policy.mean, batch.actions.shape, "new_policy.mean") * comp
    kl = masked_gaussian_kl(batch.old_mean * comp, batch.std, mean_new, batch.std, comp) * mask
    kl_mean = kl.sum() / n_valid
    kl_loss = config.coef_kl * kl_mean
    entropy = (new_policy.entropy.detach().reshape(shape) * mask).sum() / n_valid
    flow_mask = batch.flow_mask
    k_active = (comp.sum(dim=(2, 3)) / 3.0).clamp(min=1.0)       # K = number of active atoms
    per_t = F.huber_loss(mean_new, batch.flow_targets * comp, reduction="none", delta=1.0).sum(dim=(2, 3))
    flow_loss = ((per_t / (k_active * config.flow_d0 ** 2)) * flow_mask).sum() / flow_mask.sum().clamp(min=1)
    bc_loss = mean_new.new_zeros(())
    if getattr(config, "coef_bc", 0.0) > 0.0 and batch.anchor_mask is not None:
        # BC anchor: Huber distance to the frozen initial-actor mean (flow-normalised)
        per_a = F.huber_loss(mean_new, batch.anchor_targets * comp, reduction="none", delta=1.0).sum(dim=(2, 3))
        bc_loss = ((per_a / (k_active * config.flow_d0 ** 2)) * batch.anchor_mask).sum() \
            / batch.anchor_mask.sum().clamp(min=1)
    loss = policy_loss + config.coef_value * value_loss + kl_loss - config.coef_entropy * entropy \
        + config.coef_flow * flow_loss + getattr(config, "coef_bc", 0.0) * bc_loss
    if not bool(torch.isfinite(loss)):
        raise RPLossError("NONFINITE_LOSS", "total loss is non-finite")
    with torch.no_grad():
        ratio_m = ratio[mask]
        clip_frac = float(((ratio_m - 1.0).abs() > config.clip).float().mean())
        approx_kl = float((-log_ratio[mask]).mean())
    return RPLossBreakdown(
        loss=loss, policy_loss=policy_loss.detach(), value_loss=value_loss.detach(), kl_loss=kl_loss.detach(),
        entropy=entropy.detach(), flow_loss=flow_loss.detach(), approx_kl=approx_kl, clip_frac=clip_frac,
        ratio_mean=float(ratio_m.mean()), ratio_min=float(ratio_m.min()), ratio_max=float(ratio_m.max()),
        kl_mean=float(kl_mean.detach()), n_valid=n_valid, bc_loss=float(bc_loss.detach()))


__all__ = ["LOSS_SCHEMA", "RPLossBreakdown", "RPLossError", "ppo_loss"]
