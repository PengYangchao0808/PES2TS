"""RP-RL actor components (torch, V7.0): frozen reference MOVE + residual head.

* :class:`FrozenReferenceMove` runs the frozen V6 dual-decoder MOVE path
  (CoarseEncoder → LatentBridge → M1) in ``eval()`` + ``no_grad`` and projects
  the reference mean to the RP active core (MaskCrosswalk v1 rule 2: RP ⊆
  forward-view key; dropped CV components are counted, never trained on).
* :class:`ResidualActor` is an SO(3)-equivariant head: invariant scalars
  (Gram matrices / norms of per-atom direction vectors, element identity,
  budget) go through an MLP that produces coefficients for an *equivariant*
  direction basis, so the output rotates with the input and is exactly zero
  on non-active atoms.  The final layer is zero-initialised: a fresh residual
  reproduces the reference mean bit-for-bit (parity test).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Final, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from pes2ts_v5.models.dual_decoder.coarse_encoder import state_dict_sha256
from pes2ts_v5.models.dual_decoder.contracts import DecoderContextV1
from pes2ts_v5.models.dual_decoder.model import DualDecoderModel
from pes2ts_v5.models.rp_rl.distribution import MaskedGaussian

N_DIRECTION_BASIS: Final[int] = 4
A_REF: Final[float] = 0.08
EPS: Final[float] = 1e-8


class RPActorError(RuntimeError):
    """Typed refusal of the RP actor layer (``code`` / ``detail``)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)
        self.detail = str(detail)


@dataclass(frozen=True, slots=True)
class RPReferenceOutput:
    """Frozen reference MOVE output projected to the RP mask."""

    mean: torch.Tensor              # [N,3], zero outside the active core
    raw_u: torch.Tensor             # [K,3] key rows (unprojected)
    key_index: torch.Tensor         # [K] atom positions in frozen order
    n_dropped: int                  # CV-only key rows not in the RP core
    node_h: torch.Tensor | None     # [N,48] frozen node features (critic)
    graph_z: torch.Tensor | None    # [G,64] frozen graph latent (critic)
    context: DecoderContextV1 | None = None


class _ReferenceCore(nn.Module):
    """Shared projection logic; subclasses provide the raw key-row move ``u``.

    The RP ``active_mask`` is a *per-episode* argument (never a module
    buffer) so the frozen weights and the policy version do not depend on
    the reaction being rolled out.
    """

    kind: str = "abstract"
    reference_sha256: str = ""

    def project(self, raw_u: torch.Tensor, key_index: torch.Tensor,
                active_mask: torch.Tensor, *, node_h: torch.Tensor | None = None,
                graph_z: torch.Tensor | None = None,
                context: DecoderContextV1 | None = None) -> RPReferenceOutput:
        key = torch.as_tensor(key_index, dtype=torch.long, device=raw_u.device)
        if key.shape != (raw_u.shape[0],):
            raise RPActorError("KEY_SHAPE", "raw_u rows must match key_index")
        active = torch.as_tensor(active_mask, dtype=torch.bool, device=raw_u.device)
        _require_mask(active)
        in_key = torch.zeros_like(active)
        in_key[key] = True
        if bool((active & ~in_key).any()):
            raise RPActorError("RP_MASK_NOT_SUBSET_OF_KEY",
                               "RP active core must be a subset of the forward-view key set")
        active_rows = active[key]
        mean = torch.zeros((active.shape[0], 3), dtype=raw_u.dtype, device=raw_u.device)
        mean = mean.index_put((key[active_rows],), raw_u[active_rows])
        return RPReferenceOutput(mean=mean, raw_u=raw_u, key_index=key,
                                 n_dropped=int((~active_rows).sum()), node_h=node_h,
                                 graph_z=graph_z, context=context)

    def forward(self, forward_view: Mapping[str, torch.Tensor],
                *, active_mask: torch.Tensor) -> RPReferenceOutput:
        raise NotImplementedError


def _require_mask(mask: torch.Tensor) -> None:
    if mask.dtype != torch.bool or mask.ndim != 1 or not bool(mask.any()):
        raise RPActorError("MASK_INVALID", "active_mask must be a non-empty bool[N]")


class FrozenReferenceMove(_ReferenceCore):
    """Frozen V6 MOVE path (CoarseEncoder + LatentBridge + M1 ResidualMLP)."""

    kind: Final[str] = "dual_decoder"

    def __init__(self, model: DualDecoderModel) -> None:
        super().__init__()
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.reference_sha256 = state_dict_sha256(
            {k: v for k, v in self.model.state_dict().items() if not k.startswith("process_decoder.")})
        self.forward_count = 0

    @classmethod
    def load(cls, *, move_checkpoint: str, qc_schema: str = "eg11",
             seed: int = 17, expected_sha256: str | None = None) -> "FrozenReferenceMove":
        from pes2ts_v5.models.dual_decoder.model import load_dual_decoder_from_checkpoint

        model = load_dual_decoder_from_checkpoint(move_checkpoint, seed=seed,
                                                  active_track="move", qc_schema=qc_schema)
        ref = cls(model)
        if expected_sha256 is not None and ref.reference_sha256 != expected_sha256:
            raise RPActorError("REFERENCE_SHA", f"{ref.reference_sha256} != {expected_sha256}")
        return ref

    def forward(self, forward_view: Mapping[str, torch.Tensor],
                *, active_mask: torch.Tensor) -> RPReferenceOutput:
        with torch.no_grad():
            packet = self.model.encoder(forward_view)
            ctx = self.model.bridge.build_context(packet, forward_view)
            out = self.model.forward_context(ctx)
        self.forward_count += 1
        return self.project(out["u"], forward_view["key_index"], active_mask,
                            node_h=packet.node_h, graph_z=packet.z, context=ctx)


class DummyReferenceMove(_ReferenceCore):
    """Deterministic geometric stand-in (tests/smoke only; ``kind="dummy"``)."""

    kind: Final[str] = "dummy"

    def __init__(self, *, scale: float = 0.01, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.scale = nn.Parameter(torch.tensor([float(scale)], dtype=torch.float32))
        self.proj = nn.Parameter(torch.randn(48, 3, generator=g) * 0.01)
        self.reference_sha256 = state_dict_sha256(self.state_dict())

    def forward(self, forward_view: Mapping[str, torch.Tensor],
                *, active_mask: torch.Tensor) -> RPReferenceOutput:
        with torch.no_grad():
            pos = forward_view["pos"].to(torch.float32)
            key = forward_view["key_index"].long()
            centre = pos.mean(dim=0, keepdim=True)
            u = torch.tanh((pos[key] - centre) / A_REF) * self.scale * 4.0
            node_h = (pos - centre) @ self.proj.T
        return self.project(u, key, active_mask, node_h=node_h, graph_z=None)


def _gram_features(basis: torch.Tensor) -> torch.Tensor:
    """Rotation/translation invariant features of a direction basis [N,B,3]."""
    norm = basis.norm(dim=-1, keepdim=True)
    unit = basis / (norm + EPS)
    gram = torch.einsum("nbd,ncd->nbc", unit, unit)
    n_basis = basis.shape[1]
    iu = torch.triu_indices(n_basis, n_basis)
    cos = gram[:, iu[0], iu[1]]
    return torch.cat([cos, torch.log1p(norm.squeeze(-1) / A_REF)], dim=-1)


class ResidualActor(nn.Module):
    """SO(3)-equivariant residual head; zero-initialised final layer."""

    def __init__(self, *, n_atom_scalars: int, n_global_scalars: int, hidden_dim: int = 64,
                 u_max: float = 0.20, seed: int = 17) -> None:
        super().__init__()
        self.n_atom_scalars = int(n_atom_scalars)
        self.n_global_scalars = int(n_global_scalars)
        self.u_max = float(u_max)
        n_inv = N_DIRECTION_BASIS * (N_DIRECTION_BASIS + 1) // 2 + N_DIRECTION_BASIS
        in_dim = n_inv + self.n_atom_scalars + self.n_global_scalars
        g = torch.Generator().manual_seed(int(seed))
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, N_DIRECTION_BASIS)
        with torch.no_grad():
            for layer in (self.fc1, self.fc2):
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=g)
                                   / math.sqrt(layer.weight.shape[1]))
                layer.bias.zero_()
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, *, xyz: torch.Tensor, active_mask: torch.Tensor,
                reference_mean: torch.Tensor, previous_delta_eff: torch.Tensor | None,
                atom_scalars: torch.Tensor, global_scalars: torch.Tensor) -> torch.Tensor:
        if xyz.ndim != 2 or xyz.shape[-1] != 3:
            raise RPActorError("XYZ_SHAPE", "xyz must be [N,3]")
        active = torch.as_tensor(active_mask, dtype=torch.bool, device=xyz.device)
        prev = torch.zeros_like(xyz) if previous_delta_eff is None else previous_delta_eff
        core = xyz[active].mean(dim=0, keepdim=True)
        basis = torch.stack([
            reference_mean,                                  # frozen reference direction
            xyz - core,                                      # to the active-core centroid
            xyz - xyz.mean(dim=0, keepdim=True),             # to the molecular centroid
            prev,                                            # previous effective displacement
        ], dim=1)
        invariant = torch.cat([
            _gram_features(basis),
            atom_scalars.to(xyz.dtype),
            global_scalars.to(xyz.dtype).unsqueeze(0).expand(xyz.shape[0], -1),
        ], dim=-1)
        hidden = F.silu(self.fc1(self.norm(invariant)))
        hidden = F.silu(self.fc2(hidden))
        coeff = self.head(hidden)
        unit = basis / (basis.norm(dim=-1, keepdim=True) + EPS)
        direction = torch.einsum("nb,nbd->nd", coeff, unit)
        # Radial squash (norm only) keeps equivariance (a componentwise tanh would not).
        # Exactly ``direction`` near zero -> unit Jacobian at the zero initialisation.
        r = direction.norm(dim=-1, keepdim=True)
        safe_r = torch.where(r > 0, r, torch.ones_like(r))
        factor = torch.where(r > 0, torch.tanh(safe_r / self.u_max) * self.u_max / safe_r,
                             torch.ones_like(r))
        residual = direction * factor
        return residual * active.unsqueeze(-1).to(residual.dtype)


@dataclass(frozen=True, slots=True)
class RPPolicyOutput:
    mean: torch.Tensor
    std: torch.Tensor
    sample: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    active_mask: torch.Tensor
    reference_mean: torch.Tensor
    residual: torch.Tensor
    distribution: MaskedGaussian | None = None

    @property
    def component_mask(self) -> torch.Tensor:
        return self.active_mask.unsqueeze(-1).expand(-1, 3)


def policy_version_of(*modules: nn.Module) -> str:
    """sha256 over the trainable parameters (frozen parts excluded)."""
    h = hashlib.sha256()
    for module in modules:
        trainable = {k: v.detach() for k, v in module.named_parameters() if v.requires_grad}
        if not trainable:
            raise RPActorError("POLICY_VERSION_EMPTY", "no trainable parameters")
        h.update(state_dict_sha256(trainable).encode("utf-8"))
    return h.hexdigest()


def make_policy_output(reference_mean: torch.Tensor, residual: torch.Tensor,
                       active_mask: torch.Tensor, *, std: float,
                       generator: torch.Generator | None = None) -> RPPolicyOutput:
    mask = torch.as_tensor(active_mask, dtype=torch.bool, device=reference_mean.device)
    mean = (reference_mean + residual) * mask.unsqueeze(-1)
    dist = MaskedGaussian(mean, std, mask.unsqueeze(-1).expand(-1, 3))
    sample = dist.sample(generator=generator)
    log_prob = dist.log_prob(sample)
    entropy = dist.entropy()
    return RPPolicyOutput(mean=dist.mean, std=dist.std, sample=sample, log_prob=log_prob,
                          entropy=entropy, active_mask=mask, reference_mean=reference_mean,
                          residual=residual, distribution=dist)


__all__ = [
    "A_REF", "N_DIRECTION_BASIS", "DummyReferenceMove", "FrozenReferenceMove",
    "RPActorError", "RPReferenceOutput", "RPPolicyOutput", "ResidualActor",
    "make_policy_output", "policy_version_of",
]
