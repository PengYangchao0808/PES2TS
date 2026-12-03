"""RP-RL privileged critic (torch, V7.0).

``RPCritic`` maps a *critic-only* view to V(s): frozen pooled encoder
features (node ``h`` mean/sum over the active core + graph latent ``z``,
all produced by the frozen reference pass) plus privileged scalars that the
Actor must never see (``causal_progress``, ``d_t``, remaining budget, physics
quality flags, start-referenced energy).  The input view is built separately
by :func:`pes2ts_v5.data.rp_views.build_critic_view`; no future information
(IRC arc length, reference TS, final score) is accepted here.
"""

from __future__ import annotations

import math
from typing import Final

import torch
import torch.nn as nn

from pes2ts_v5.models.rp_rl.actor import RPActorError

#: Fixed column order of the privileged scalar block (critic only, never Actor).
PRIVILEGED_SCALARS: Final[tuple[str, ...]] = (
    "causal_progress", "d_t", "d_t_valid",
    "steps_remaining", "gradient_calls_remaining", "cpu_seconds_remaining", "wall_seconds_remaining",
    "energy_relative", "energy_valid",
    "quality_converged", "quality_maxiter_soft", "quality_unobserved", "quality_failed",
)
N_PRIVILEGED: Final[int] = len(PRIVILEGED_SCALARS)
NODE_DIM: Final[int] = 48
GRAPH_DIM: Final[int] = 64


class RPCritic(nn.Module):
    """Small MLP: [pooled frozen features | privileged scalars] -> V(s)."""

    def __init__(self, *, hidden_dim: int = 128, n_layers: int = 2, node_dim: int = NODE_DIM,
                 graph_dim: int = GRAPH_DIM, n_privileged: int = N_PRIVILEGED, seed: int = 17) -> None:
        super().__init__()
        self.node_dim, self.graph_dim, self.n_privileged = int(node_dim), int(graph_dim), int(n_privileged)
        in_dim = 2 * self.node_dim + self.graph_dim + self.n_privileged
        g = torch.Generator().manual_seed(int(seed))
        layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
        width = in_dim
        for _ in range(int(n_layers)):
            lin = nn.Linear(width, hidden_dim)
            with torch.no_grad():
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) / math.sqrt(width))
                lin.bias.zero_()
            layers += [lin, nn.SiLU()]
            width = hidden_dim
        head = nn.Linear(width, 1)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
        layers.append(head)
        self.mlp = nn.Sequential(*layers)

    def features(self, *, node_h: torch.Tensor | None, graph_z: torch.Tensor | None,
                 active_mask: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        if privileged.ndim != 2 or privileged.shape[-1] != self.n_privileged:
            raise RPActorError("CRITIC_INPUT", f"privileged must be [G,{self.n_privileged}]")
        g = privileged.shape[0]
        if graph_z is None:
            graph_z = privileged.new_zeros((g, self.graph_dim))
        if node_h is None:
            pooled = privileged.new_zeros((g, 2 * self.node_dim))
        else:
            mask = active_mask.to(torch.float32)[None, :, None]           # [1,N,1]
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = torch.cat([(node_h[None] * mask).sum(1) / denom.squeeze(1),
                                (node_h[None] * mask).sum(1) / denom.squeeze(1)], dim=-1)
        return torch.cat([pooled, graph_z.to(privileged.dtype), privileged.to(torch.float32)], dim=-1)

    def forward(self, *, node_h: torch.Tensor | None, graph_z: torch.Tensor | None,
                active_mask: torch.Tensor, privileged: torch.Tensor) -> torch.Tensor:
        """Return V(s) with shape ``[G]``."""
        feats = self.features(node_h=node_h, graph_z=graph_z, active_mask=active_mask,
                              privileged=privileged)
        return self.mlp(feats).squeeze(-1)


__all__ = ["GRAPH_DIM", "N_PRIVILEGED", "NODE_DIM", "PRIVILEGED_SCALARS", "RPCritic"]
