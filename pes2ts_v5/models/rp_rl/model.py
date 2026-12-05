"""RPActorCritic: frozen reference (+ frozen PROCESS) + residual actor + critic.

Trainable parameters live only in ``actor`` and ``critic``; everything from
the V6 reference is ``requires_grad=False``, excluded from
``parameter_groups`` and guarded by gradient hooks that refuse any non-zero
gradient on a frozen parameter.  ``policy_version`` is the sha256 of the
trainable state (actor) and changes iff the actor changes.  Checkpoints are
strict (``load_state_dict(strict=True)``), carry state-dict hashes and a
capability map, and refuse to load over a different frozen reference.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import torch
import torch.nn as nn

from pes2ts_core.contracts.rp_actions import ACTION_STD_A
from pes2ts_v5.models.dual_decoder.coarse_encoder import state_dict_sha256
from pes2ts_v5.models.dual_decoder.model import DualDecoderModel
from pes2ts_v5.models.rp_rl.actor import (
    ResidualActor,
    RPActorError,
    RPPolicyOutput,
    RPReferenceOutput,
    make_policy_output,
    policy_version_of,
)
from pes2ts_v5.models.rp_rl.critic import RPCritic
from pes2ts_v5.models.rp_rl.distribution import MaskedGaussian

if TYPE_CHECKING:  # imported lazily to avoid a data <-> models cycle
    from pes2ts_v5.data.rp_views import RPActorView, RPCriticView

CAPABILITY_SCHEMA: Final[str] = "pes2ts_rp_actor_critic_capability_v1"
CHECKPOINT_SCHEMA: Final[str] = "pes2ts_rp_actor_critic_checkpoint_v1"


def _refuse_backward(module: nn.Module, grad_input: tuple, grad_output: tuple) -> None:
    raise RPActorError("FROZEN_BACKWARD", f"{type(module).__name__} is frozen; autograd reached it")


def _atomic_save(payload: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, out)
    return out


class RPActorCritic(nn.Module):
    """Actor (frozen reference + residual) and privileged critic."""

    def __init__(self, *, reference_move: nn.Module, process_reference: DualDecoderModel | None,
                 actor: ResidualActor, critic: RPCritic, action_std: float = ACTION_STD_A,
                 cache_size: int = 4096) -> None:
        super().__init__()
        if action_std != ACTION_STD_A:
            raise RPActorError("ACTOR_STD_FIXED", f"action_std must be {ACTION_STD_A}")
        self.reference_move = reference_move
        self.reference_move.eval()
        for p in self.reference_move.parameters():
            p.requires_grad_(False)
        self.process_reference = process_reference
        self.actor = actor
        self.critic = critic
        self.action_std = float(action_std)
        self._cache: OrderedDict[str, RPReferenceOutput] = OrderedDict()
        self._cache_size = int(cache_size)
        if process_reference is not None:
            process_reference.eval()
            for p in process_reference.parameters():
                p.requires_grad_(False)
        for p in self.frozen_parameters():
            p.requires_grad_(False)
        self._register_frozen_hooks()
        self._frozen_sha256 = state_dict_sha256(
            {k: v for k, v in self.state_dict().items() if not k.startswith(("actor.", "critic."))})

    # -- construction ----------------------------------------------------------
    @classmethod
    def build(cls, *, reference_move: nn.Module, process_reference: DualDecoderModel | None,
              actor_config, critic_config) -> "RPActorCritic":
        from pes2ts_v5.data.rp_views import ATOM_SCALARS, GLOBAL_SCALARS

        actor = ResidualActor(n_atom_scalars=len(ATOM_SCALARS), n_global_scalars=len(GLOBAL_SCALARS),
                              hidden_dim=actor_config.hidden_dim, u_max=actor_config.u_max,
                              seed=actor_config.seed)
        critic = RPCritic(hidden_dim=critic_config.hidden_dim, n_layers=critic_config.n_layers,
                          seed=actor_config.seed + 1)
        return cls(reference_move=reference_move, process_reference=process_reference,
                   actor=actor, critic=critic, action_std=actor_config.action_std)

    # -- parameters ------------------------------------------------------------
    def train(self, mode: bool = True) -> "RPActorCritic":
        """``train()`` never re-enables train mode inside the frozen references
        (dropout / normalisation drift would silently change the policy mean)."""
        super().train(mode)
        self.reference_move.eval()
        if self.process_reference is not None:
            self.process_reference.eval()
        return self

    def frozen_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if not p.requires_grad]

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def _register_frozen_hooks(self) -> None:
        """Refuse autograd inside frozen submodules (param hooks cannot be
        attached to ``requires_grad=False`` leaves); ``assert_frozen_gradients_clean``
        additionally checks ``.grad`` after every backward."""
        for module in (self.reference_move, self.process_reference):
            if module is None:
                continue
            for sub in list(module.modules())[1:]:   # leaf layers return tensors (hook requirement)
                if isinstance(sub, (nn.Linear, nn.LayerNorm, nn.Embedding)):
                    sub.register_full_backward_hook(_refuse_backward)

    def parameter_groups(self, actor_lr: float = 1e-4, critic_lr: float = 3e-4) -> list[dict[str, Any]]:
        groups = []
        frozen = {id(p) for p in self.frozen_parameters()}
        for name, module, lr in (("actor", self.actor, actor_lr), ("critic", self.critic, critic_lr)):
            params = [p for p in module.parameters() if p.requires_grad]
            if not params:
                raise RPActorError("NO_TRAINABLE_PARAMS", f"{name} has no trainable parameters")
            if any(id(p) in frozen for p in params):
                raise RPActorError("FROZEN_IN_OPTIMIZER", f"{name} group contains a frozen parameter")
            groups.append({"params": params, "lr": float(lr), "name": name})
        return groups

    def assert_frozen_gradients_clean(self) -> None:
        for name, p in self.named_parameters():
            if p.grad is None:
                continue
            if not p.requires_grad and bool(torch.any(p.grad != 0)):
                raise RPActorError("FROZEN_GRADIENT", f"{name}.grad is non-zero")
            if p.requires_grad and not bool(torch.all(torch.isfinite(p.grad))):
                raise RPActorError("NONFINITE_GRADIENT", f"{name}.grad is non-finite")

    # -- forward pieces --------------------------------------------------------
    def reference(self, view: RPActorView) -> RPReferenceOutput:
        key = view.cache_key
        cached = self._cache.get(key)
        if cached is None:
            cached = self.reference_move(view.forward_view, active_mask=view.active_mask)
            self._cache[key] = cached
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return cached

    def process_pred(self, reference: RPReferenceOutput) -> torch.Tensor | None:
        if self.process_reference is None or reference.context is None:
            return None
        with torch.no_grad():
            out = self.process_reference.forward_context(reference.context)
        return torch.stack([out["q"].reshape(-1)[0], out["endpoint_logit"].reshape(-1)[0],
                            out["order_score"].reshape(-1)[0]])

    def _residual(self, view: RPActorView, reference_mean: torch.Tensor) -> torch.Tensor:
        return self.actor(xyz=view.xyz, active_mask=view.active_mask, reference_mean=reference_mean,
                          previous_delta_eff=view.previous_delta_eff,
                          atom_scalars=view.atom_scalars, global_scalars=view.global_scalars)

    def _distribution(self, view: RPActorView, reference_mean: torch.Tensor,
                      residual: torch.Tensor) -> MaskedGaussian:
        mask = view.active_mask
        mean = (reference_mean + residual) * mask.unsqueeze(-1)
        return MaskedGaussian(mean, self.action_std, mask.unsqueeze(-1).expand(-1, 3))

    @torch.no_grad()
    def act(self, view: RPActorView, *, generator: torch.Generator | None = None) -> RPPolicyOutput:
        reference = self.reference(view)
        residual = self._residual(view, reference.mean)
        return make_policy_output(reference.mean, residual, view.active_mask, std=self.action_std,
                                  generator=generator)

    def evaluate(self, view: RPActorView, action: torch.Tensor) -> RPPolicyOutput:
        """Differentiable re-evaluation of ``action`` under the current actor (PPO)."""
        reference = self.reference(view)
        residual = self._residual(view, reference.mean)
        dist = self._distribution(view, reference.mean, residual)
        return RPPolicyOutput(mean=dist.mean, std=dist.std, sample=action,
                              log_prob=dist.log_prob(action), entropy=dist.entropy(),
                              active_mask=view.active_mask, reference_mean=reference.mean,
                              residual=residual, distribution=dist)

    def actor_mean(self, view: RPActorView) -> torch.Tensor:
        """Differentiable mean (flow adaptation)."""
        reference = self.reference(view)
        return self._distribution(view, reference.mean, self._residual(view, reference.mean)).mean

    def value(self, view: RPCriticView) -> torch.Tensor:
        reference = self.reference(view.actor)
        return self.critic(node_h=reference.node_h, graph_z=reference.graph_z,
                           active_mask=view.actor.active_mask,
                           privileged=view.privileged.unsqueeze(0)).squeeze(0)

    # -- identity / checkpoint -------------------------------------------------
    @property
    def policy_version(self) -> str:
        return policy_version_of(self.actor)

    @property
    def frozen_sha256(self) -> str:
        return self._frozen_sha256

    def capability_map(self) -> dict[str, Any]:
        return {
            "schema": CAPABILITY_SCHEMA, "kind": getattr(self.reference_move, "kind", "unknown"),
            "move_reference_sha256": getattr(self.reference_move, "reference_sha256", ""),
            "process_reference_sha256": None if self.process_reference is None
            else state_dict_sha256(self.process_reference.state_dict()),
            "process_available": self.process_reference is not None,
            "energy_reference": "start", "action_std": self.action_std,
            "actor_params": sum(p.numel() for p in self.actor.parameters()),
            "critic_params": sum(p.numel() for p in self.critic.parameters()),
        }

    def describe(self) -> dict[str, Any]:
        return {"policy_version": self.policy_version, "frozen_sha256": self.frozen_sha256,
                "n_frozen_params": len(self.frozen_parameters()),
                "n_trainable_params": len(self.trainable_parameters()),
                "capability": self.capability_map()}

    def save_checkpoint(self, path: str | Path, **extra: Any) -> dict[str, Any]:
        state = self.state_dict()
        payload = {"schema": CHECKPOINT_SCHEMA, "model_state": state,
                   "state_sha256": state_dict_sha256(state), "policy_version": self.policy_version,
                   "frozen_sha256": self.frozen_sha256, "capability": self.capability_map(),
                   **extra}
        _atomic_save(payload, path)
        return {"path": str(path), "state_sha256": payload["state_sha256"],
                "policy_version": payload["policy_version"]}

    def load_checkpoint(self, path: str | Path, *, strict: bool = True) -> dict[str, Any]:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        if payload.get("schema") != CHECKPOINT_SCHEMA:
            raise RPActorError("CHECKPOINT_SCHEMA", f"unsupported schema {payload.get('schema')!r}")
        state = payload["model_state"]
        if state_dict_sha256(state) != payload["state_sha256"]:
            raise RPActorError("CHECKPOINT_SHA", "model_state sha mismatch")
        if payload["frozen_sha256"] != self.frozen_sha256:
            raise RPActorError("FROZEN_MISMATCH", "checkpoint was produced over a different reference")
        self.load_state_dict(state, strict=strict)
        self._cache.clear()
        if strict and self.policy_version != payload["policy_version"]:
            raise RPActorError("POLICY_VERSION_MISMATCH", "actor sha differs after strict load")
        return {k: v for k, v in payload.items() if k != "model_state"}


__all__ = ["CAPABILITY_SCHEMA", "CHECKPOINT_SCHEMA", "RPActorCritic"]
