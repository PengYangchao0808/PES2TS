"""Day-2 staging helpers: warm starts (actor / critic) and the BC anchor policy.

``load_init`` copies ONLY the actor (BC / Stage-1 anchor) and/or critic (Stage-A
warm-up) weights from a checkpoint -- never optimizer or iteration state (that
is ``resume``).  :class:`ActorAnchor` is a frozen deep copy of the initial
residual actor used as the reference of the BC anchor penalty.
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from pes2ts_core.utils.hashing import sha256_file
from pes2ts_v5.models.rp_rl.model import RPActorCritic


class ActorAnchor:
    """Frozen copy of the initial residual actor (reference of the BC anchor penalty)."""

    def __init__(self, actor) -> None:
        self.actor = copy.deepcopy(actor).eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)

    def __call__(self, view, model: RPActorCritic) -> np.ndarray:
        """Anchor policy mean ``(reference + anchor residual) * mask`` at ``view``."""
        with torch.no_grad():
            ref = model.reference(view)
            residual = self.actor(xyz=view.xyz, active_mask=view.active_mask, reference_mean=ref.mean,
                                  previous_delta_eff=view.previous_delta_eff, atom_scalars=view.atom_scalars,
                                  global_scalars=view.global_scalars)
            return ((ref.mean + residual) * view.active_mask.unsqueeze(-1)).cpu().numpy()


def _load_part(model: RPActorCritic, path: str, prefix: str) -> dict:
    from pes2ts_v5.training.rp_dispatch import (
        RPDispatchError,  # lazy: rp_dispatch imports this module
    )

    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if payload.get("frozen_sha256") != model.frozen_sha256:
        raise RPDispatchError("FROZEN_MISMATCH", f"{path}: produced over a different frozen reference")
    state = payload["model_state"]
    getattr(model, prefix).load_state_dict({k[len(prefix) + 1:]: v for k, v in state.items()
                                            if k.startswith(prefix + ".")}, strict=True)
    model._cache.clear()
    return {"path": str(path), "sha256": sha256_file(path), "checkpoint_policy_version": payload.get("policy_version")}


def load_init(model: RPActorCritic, *, actor: str | None = None, critic: str | None = None) -> dict:
    """Warm start the actor and/or the critic from checkpoints (typed refusal on mismatch)."""
    out: dict = {}
    if actor:
        out["actor"] = _load_part(model, actor, "actor")
    if critic:
        out["critic"] = _load_part(model, critic, "critic")
    return out


__all__ = ["ActorAnchor", "load_init"]
