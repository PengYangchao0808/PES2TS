"""Masked diagonal Gaussian policy distribution for RP-RL (torch, V7.0).

The probability dimension of the RP action is the ``[N,3]`` boolean
``component_mask`` of the active core: non-masked components are *not*
random variables.  They contribute exactly zero to ``log_prob`` / ``entropy``
/ KL and sampled actions are exactly zero there (never clamped: the raw
sample of the masked dims is the only thing that is evaluated).

All reductions are over the last two axes (atoms, xyz), so a ``[N,3]``
distribution yields a scalar log-prob and a ``[B,T,N,3]`` batch yields
``[B,T]`` — the shape PPO consumes.  ``log_prob`` matches the numpy
contract function ``gaussian_log_prob`` bit-for-bit up to 1e-6.
"""

from __future__ import annotations

import math
from typing import Final

import torch

from pes2ts_core.contracts.rp_actions import RPActionError

LOG_2PI: Final[float] = math.log(2.0 * math.pi)


def _as_mask(component_mask: torch.Tensor, shape: torch.Size, device: torch.device) -> torch.Tensor:
    mask = component_mask.to(device=device, dtype=torch.bool)
    if mask.shape != shape:
        raise RPActionError("SHAPE_MISMATCH", f"component_mask {tuple(mask.shape)} != {tuple(shape)}")
    return mask


def masked_gaussian_kl(mean_p: torch.Tensor, std_p: torch.Tensor,
                       mean_q: torch.Tensor, std_q: torch.Tensor,
                       component_mask: torch.Tensor) -> torch.Tensor:
    """Closed-form KL(p || q) per sample for diagonal Gaussians on masked dims.

    ``KL = log(sq/sp) + (sp^2 + (mp-mq)^2) / (2 sq^2) - 1/2`` per component,
    summed over the masked components only (shape ``mask.shape[:-2]``).
    """
    mask = component_mask.to(torch.bool)
    std_p = torch.broadcast_to(torch.as_tensor(std_p, dtype=mean_p.dtype, device=mean_p.device), mean_p.shape)
    std_q = torch.broadcast_to(torch.as_tensor(std_q, dtype=mean_p.dtype, device=mean_p.device), mean_p.shape)
    var_p = std_p * std_p
    var_q = torch.where(mask, std_q * std_q, torch.ones_like(std_q))
    per = torch.log(std_q / std_p) + (var_p + (mean_p - mean_q) ** 2) / (2.0 * var_q) - 0.5
    return (per * mask).sum(dim=-1).sum(dim=-1)


class MaskedGaussian:
    """Independent per-component Gaussian on the masked action dimensions."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor | float,
                 component_mask: torch.Tensor) -> None:
        if mean.ndim < 2:
            raise RPActionError("SHAPE_MISMATCH", "mean must have shape [..., N, 3]")
        mask = _as_mask(component_mask, mean.shape, mean.device)
        std_t = torch.as_tensor(std, dtype=mean.dtype, device=mean.device)
        if std_t.ndim == 0:
            std_t = std_t.expand(mean.shape)
        elif std_t.shape != mean.shape:
            raise RPActionError("SHAPE_MISMATCH", "std must be scalar or mean-shaped")
        if not bool(torch.all(torch.isfinite(std_t[mask]) & (std_t[mask] > 0.0))):
            raise RPActionError("STD_INVALID", "std must be finite and positive on masked dims")
        if not bool(torch.all(torch.isfinite(mean[mask]))):
            raise RPActionError("LOGPROB_NONFINITE", "mean has non-finite masked values")
        self.component_mask = mask
        self.mean = mean * mask
        #: ``1.0`` on non-dimensions keeps ``log``/division finite; they are masked out.
        self.std = torch.where(mask, std_t, torch.ones_like(std_t))

    # -- properties -----------------------------------------------------------
    @property
    def n_components(self) -> int:
        return int(self.component_mask.sum())

    @property
    def std_is_fixed(self) -> bool:
        return not self.std.requires_grad

    @property
    def entropy_has_gradient(self) -> bool:
        """With a fixed std the entropy is a constant: no gradient reaches the actor."""
        return self.std.requires_grad

    # -- sampling / density ----------------------------------------------------
    def sample(self, *, generator: torch.Generator | None = None) -> torch.Tensor:
        eps = torch.randn(self.mean.shape, dtype=self.mean.dtype, device=self.mean.device,
                          generator=generator)
        return self.component_mask * (self.mean + self.std * eps)

    def component_log_prob(self, action: torch.Tensor) -> torch.Tensor:
        z = (action - self.mean) / self.std
        per = -0.5 * z * z - torch.log(self.std) - 0.5 * LOG_2PI
        return per * self.component_mask

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        return self.component_log_prob(action).sum(dim=-1).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        per = 0.5 * (LOG_2PI + 1.0) + torch.log(self.std)
        value = (per * self.component_mask).sum(dim=-1).sum(dim=-1)
        return value if self.std.requires_grad else value.detach()

    # -- divergences -----------------------------------------------------------
    def kl_divergence(self, other: "MaskedGaussian") -> torch.Tensor:
        """KL(self || other)."""
        return masked_gaussian_kl(self.mean, self.std, other.mean, other.std, self.component_mask)

    def reverse_kl(self, other: "MaskedGaussian") -> torch.Tensor:
        """KL(other || self)."""
        return other.kl_divergence(self)

    def approx_kl(self, other: "MaskedGaussian", action: torch.Tensor) -> torch.Tensor:
        """Per-sample ``-(log other - log self)`` (Schulman k3 estimator input)."""
        return self.log_prob(action) - other.log_prob(action)


__all__ = ["LOG_2PI", "MaskedGaussian", "masked_gaussian_kl"]
