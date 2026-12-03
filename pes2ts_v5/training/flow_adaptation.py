"""Flow (DAgger-style) adaptation round (V7.0): supervised, residual head only.

Teacher targets ``target_active_action`` supervise the *current* actor mean
(Huber, normalised by ``1/(K d0^2)`` with ``K`` = active atoms).  The loss
depends only on the residual head (the reference is frozen and the critic is
not involved).  The samples are **not** on-policy: they are produced with
``role="flow"`` and :func:`pes2ts_v5.data.rp_batch.build_batch` refuses them,
so they can never leak into a PPO update.  The KL to the collection-time
anchor (``old_mean``) is reported separately and never added to the loss.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from pes2ts_v5.data.rp_rollout import RPEpisode
from pes2ts_v5.models.rp_rl.distribution import masked_gaussian_kl


class RPFlowError(RuntimeError):
    """Typed refusal of a flow round (``code`` / ``detail``)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)
        self.detail = str(detail)


def flow_adapt_round(model, episodes_with_teacher: list[RPEpisode], *, config) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return ``(loss, report)``; the Integrator runs backward/step on ``loss``."""
    if not episodes_with_teacher:
        raise RPFlowError("FLOW_NO_EPISODES", "flow adaptation needs at least one episode")
    roles = {ep.role for ep in episodes_with_teacher}
    if roles != {"flow"}:
        raise RPFlowError("ROLE_INVALID", f"flow samples must carry role='flow', got {sorted(roles)}")
    d0 = float(getattr(config, "d0", 0.08) if hasattr(config, "d0") else config.reward.d0)
    std = float(model.action_std)
    per_episode: list[dict[str, float]] = []
    losses, kls = [], []
    n_samples = 0
    for ep in episodes_with_teacher:
        ep_losses = []
        for view, teacher in zip(ep.actor_views, ep.teacher_records, strict=True):
            if teacher is None:
                continue
            mask = view.active_mask.unsqueeze(-1).expand(-1, 3).to(torch.float32)
            target = torch.as_tensor(teacher.target_active_action, dtype=torch.float32) * mask
            k_active = float(mask.sum() / 3.0) or 1.0
            mean = model.actor_mean(view) * mask
            sample = F.huber_loss(mean, target, reduction="none", delta=1.0).sum() / (k_active * d0 ** 2)
            with torch.no_grad():
                old = torch.as_tensor(ep.transitions[len(ep_losses)].action_mean_old, dtype=torch.float32)
                kls.append(float(masked_gaussian_kl(old * mask, std, mean.detach(), std, mask.bool())))
            ep_losses.append(sample)
            n_samples += 1
        if ep_losses:
            per_episode.append({"episode_id": ep.episode_id, "n": len(ep_losses),
                                "loss": float(torch.stack(ep_losses).mean().detach())})
            losses.append(torch.stack(ep_losses).mean())
    if not losses:
        zero = sum(p.sum() for p in model.actor.parameters()) * 0.0
        return zero, {"role": "flow", "n_samples": 0, "loss": 0.0, "kl_anchor": 0.0, "per_episode": []}
    loss = torch.stack(losses).mean()
    return loss, {"role": "flow", "n_samples": n_samples, "loss": float(loss.detach()),
                  "kl_anchor": (sum(kls) / len(kls)) if kls else 0.0, "per_episode": per_episode}


__all__ = ["RPFlowError", "flow_adapt_round"]
