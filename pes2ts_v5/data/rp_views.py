"""RP-RL information views (torch, V7.0): Actor / Critic / Teacher input tensors.

Three *separately built* views (contract §4): the Actor view contains only
deployment-legal features (xyz, reaction-graph forward view, active mask,
start-referenced E/g with explicit masks, q/WBO with explicit masks, PROCESS
output, previous displacement, remaining budget).  The Critic view adds the
privileged scalars (``causal_progress``, ``d_t``).  The Teacher view carries
the target action.  :func:`assert_no_future` is the sentinel: injecting any
forbidden key fails with a typed :class:`RPViewError`, and cache keys embed
the view name so caches can never cross views.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Mapping

import numpy as np
import torch

from pes2ts_core.contracts.rp_actions import (
    FORBIDDEN_ACTOR_FIELDS,
    RPActionError,
    RPPhysicalStateV1,
)
from pes2ts_core.contracts.rp_records import canonical_sha256
from pes2ts_core.utils.hashing import JSONValue
from pes2ts_v5.data.forward_view_build import IntentRecord, build_frame
from pes2ts_v5.models.dual_decoder.bridge_spec import FORWARD_VIEW_KEYS
from pes2ts_v5.models.dual_decoder.records import SUPERVISION_KEYS
from pes2ts_v5.models.rp_rl.actor import A_REF, N_DIRECTION_BASIS
from pes2ts_v5.models.rp_rl.critic import PRIVILEGED_SCALARS

VIEW_NAMES: Final[tuple[str, ...]] = ("actor", "critic", "teacher")
ENERGY_REFERENCE_ALLOWED: Final[str] = "start"
#: Per-atom scalar invariants (deployment legal).
ATOM_SCALARS: Final[tuple[str, ...]] = (
    "is_H", "is_C", "is_N", "is_O", "is_S", "is_P", "is_halogen", "is_metal", "z_scaled",
    "degK", "is_key", "is_active", "prev_delta_valid", "log1p_dist_to_core",
)
#: Global scalar invariants (deployment legal).
GLOBAL_SCALARS: Final[tuple[str, ...]] = (
    "steps_remaining", "gradient_calls_remaining", "cpu_seconds_remaining", "wall_seconds_remaining",
    "energy_relative", "energy_valid", "quality_converged", "quality_maxiter_soft",
    "quality_unobserved", "quality_failed", "process_q", "process_endpoint", "process_order",
    "process_valid",
)
QUALITY_FLAGS: Final[tuple[str, ...]] = ("quality_converged", "quality_maxiter_soft",
                                         "quality_unobserved", "quality_failed")
#: Fields the Critic may not see either (truth / future / teacher targets).
CRITIC_FORBIDDEN_FIELDS: Final[tuple[str, ...]] = (
    "reference_ts", "reference_arc_length", "global_aligned_progress", "future_frames",
    "final_score", "optts_result", "irc_result", "frequency_result", "target_active_action",
    "target_displacement", "reward_total", "terminal_reward", "split", "family",
)
TEACHER_PRIVILEGED_FIELDS: Final[tuple[str, ...]] = ("causal_progress", "causal_progress_signed", "d_t")
ACTOR_FORBIDDEN_FIELDS: Final[tuple[str, ...]] = tuple(dict.fromkeys(
    (*FORBIDDEN_ACTOR_FIELDS, *CRITIC_FORBIDDEN_FIELDS, *TEACHER_PRIVILEGED_FIELDS,
     *SUPERVISION_KEYS, "energy_x0", "energy_reference_x0")))


class RPViewError(ValueError):
    """Typed rejection of an illegal view payload (``code`` / ``detail``)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise RPViewError(code, detail)


def assert_no_future(payload: Mapping[str, object], *, view: str) -> None:
    """Sentinel: refuse any forbidden key (top level and one nested level)."""
    _require(view in VIEW_NAMES, "VIEW_UNKNOWN", f"view must be in {VIEW_NAMES}")
    forbidden = set(CRITIC_FORBIDDEN_FIELDS + SUPERVISION_KEYS) if view == "critic" \
        else set(ACTOR_FORBIDDEN_FIELDS)
    if view == "teacher":
        forbidden = set(SUPERVISION_KEYS)
    keys = {str(k) for k in payload}
    for value in payload.values():
        if isinstance(value, Mapping):
            keys |= {str(k) for k in value}
    leak = sorted(keys & forbidden)
    _require(not leak, "FUTURE_LEAK", f"{view} view received forbidden keys {leak}")


def _cache_key(view: str, state_sha: str, extras: Mapping[str, JSONValue]) -> str:
    return canonical_sha256({"view": view, "state": state_sha, **dict(extras)})


def element_scalars(z: np.ndarray, deg_k: np.ndarray, is_key: np.ndarray, active: np.ndarray,
                    prev_valid: np.ndarray, dist_core: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.int64)
    halogen = np.isin(z, [9, 17, 35, 53, 85])
    metal = (z <= 2) & (z != 1) | np.isin(z, list(range(3, 5)) + list(range(11, 14))
                         + list(range(19, 32)) + list(range(37, 51)) + list(range(55, 86)))
    cols = [
        (z == 1), (z == 6), (z == 7), (z == 8), (z == 16), (z == 15), halogen, metal,
        z / 64.0, deg_k, is_key, active, prev_valid, np.log1p(dist_core / A_REF),
    ]
    return np.stack([np.asarray(c, dtype=np.float32) for c in cols], axis=-1)


def _quality_flags(state: RPPhysicalStateV1) -> list[float]:
    q = state.physics_quality
    return [float(q == "CONVERGED"), float(q == "MAXITER_SOFT"), float(q == "UNOBSERVED"),
            float(q not in ("CONVERGED", "MAXITER_SOFT", "UNOBSERVED"))]


@dataclass(frozen=True)
class RPActorView:
    """Deployment-legal Actor input (one step)."""

    forward_view: dict[str, torch.Tensor]
    xyz: torch.Tensor
    active_mask: torch.Tensor
    atom_scalars: torch.Tensor
    global_scalars: torch.Tensor
    budget_remaining: torch.Tensor
    previous_delta_eff: torch.Tensor | None
    energy_relative: float | None
    gradient: torch.Tensor | None
    gradient_mask: bool
    partial_charge: torch.Tensor | None
    partial_charge_mask: torch.Tensor | None
    wiberg: torch.Tensor | None
    wiberg_mask: bool
    process_pred: torch.Tensor | None
    state_sha256: str
    cache_key: str
    extras: dict[str, JSONValue] = field(default_factory=dict)

    def to_payload(self) -> dict[str, object]:
        return {"forward_view": dict(self.forward_view), "energy_relative": self.energy_relative,
                "gradient": self.gradient, "gradient_mask": self.gradient_mask,
                "partial_charge": self.partial_charge, "wiberg": self.wiberg,
                "process_pred": self.process_pred, "previous_delta_eff": self.previous_delta_eff,
                "budget_remaining": self.budget_remaining, **self.extras}


def build_actor_view(*, state: RPPhysicalStateV1, intent: IntentRecord,
                     process_pred: torch.Tensor | None = None,
                     previous_delta_eff: torch.Tensor | None = None,
                     wiberg: torch.Tensor | None = None,
                     energy_reference: str = ENERGY_REFERENCE_ALLOWED) -> RPActorView:
    """Build the Actor view of ``state``; ``energy_reference`` must be ``start``."""
    _require(energy_reference == ENERGY_REFERENCE_ALLOWED, "ENERGY_REFERENCE_FORBIDDEN",
             f"energy reference {energy_reference!r} is forbidden (only 'start')")
    n = state.n_atoms
    active = state.mask
    frame = build_frame(intent, state.xyz, n_atoms=n)
    key = np.zeros(n, dtype=bool)
    key[frame["key_index"]] = True
    _require(bool(np.all(active <= key)), "RP_MASK_NOT_SUBSET_OF_KEY",
             "RP active core must be inside the forward-view key set")
    forward_view = {k: torch.as_tensor(v) for k, v in frame.items() if k in FORWARD_VIEW_KEYS}
    prev = None if previous_delta_eff is None else torch.as_tensor(
        np.asarray(previous_delta_eff, dtype=np.float32))
    prev_valid = np.zeros(n, dtype=bool) if prev is None else np.ones(n, dtype=bool)
    pos = state.xyz
    dist_core = np.linalg.norm(pos[:, None, :] - pos[active][None, :, :], axis=-1).min(axis=1)
    atom = element_scalars(np.asarray(state.atomic_numbers), frame["degK"], frame["is_key"],
                           active, prev_valid, dist_core)
    budget = np.zeros(4, dtype=np.float32)
    if state.budget_remaining is not None:
        b = state.budget_remaining
        budget = np.array([b.steps, b.gradient_calls, b.cpu_seconds, b.wall_seconds], dtype=np.float32)
    pp = None if process_pred is None else torch.as_tensor(process_pred, dtype=torch.float32).reshape(3)
    glob = [*budget.tolist(),
            0.0 if state.energy_relative is None else float(state.energy_relative),
            float(state.energy_relative is not None), *_quality_flags(state),
            *(pp.tolist() if pp is not None else [0.0, 0.0, 0.0]),
            float(pp is not None)]
    view = RPActorView(
        forward_view=forward_view, xyz=torch.as_tensor(pos, dtype=torch.float32),
        active_mask=torch.as_tensor(active), atom_scalars=torch.as_tensor(atom),
        global_scalars=torch.as_tensor(np.asarray(glob, dtype=np.float32)),
        budget_remaining=torch.as_tensor(budget), previous_delta_eff=prev,
        energy_relative=state.energy_relative,
        gradient=None if state.gradient is None else torch.as_tensor(state.gradient, dtype=torch.float32),
        gradient_mask=state.gradient is not None,
        partial_charge=None if state.partial_charge is None else torch.as_tensor(
            state.partial_charge, dtype=torch.float32),
        partial_charge_mask=None if state.partial_charge_mask is None else torch.as_tensor(
            state.partial_charge_mask),
        wiberg=None if wiberg is None else torch.as_tensor(wiberg, dtype=torch.float32),
        wiberg_mask=wiberg is not None, process_pred=pp, state_sha256=state.state_sha256(),
        cache_key=_cache_key("actor", state.state_sha256(),
                             {"process_pred": None if pp is None else pp.tolist(), "prev": prev_valid.tolist()}))
    assert_no_future(view.to_payload(), view="actor")
    return view


@dataclass(frozen=True)
class RPCriticView:
    """Privileged Critic input: the Actor view plus ``causal_progress`` / ``d_t``."""

    actor: RPActorView
    privileged: torch.Tensor
    cache_key: str

    def to_payload(self) -> dict[str, object]:
        return {**self.actor.to_payload(), "privileged": {k: float(v) for k, v in
                zip(PRIVILEGED_SCALARS, self.privileged.tolist(), strict=True)}}


def build_critic_view(actor: RPActorView, *, causal_progress: float, d_t: float,
                      d_t_valid: bool) -> RPCriticView:
    a = actor.global_scalars.tolist()
    priv = [float(causal_progress), float(d_t), float(d_t_valid), a[0], a[1], a[2], a[3],
            a[4], a[5], a[6], a[7], a[8], a[9]]
    view = RPCriticView(actor=actor, privileged=torch.tensor(priv, dtype=torch.float32),
                        cache_key=_cache_key("critic", actor.state_sha256,
                                             {"cp": float(causal_progress), "d_t": float(d_t)}))
    assert_no_future(view.to_payload(), view="critic")
    return view


@dataclass(frozen=True)
class RPTeacherView:
    """Teacher target for one step (flow / DAgger; never an Actor input)."""

    state_sha256: str
    target_active_action: torch.Tensor
    causal_progress: float
    reward_total: float | None
    teacher_record_ref: str | None
    cache_key: str

    def to_payload(self) -> dict[str, object]:
        return {"target_active_action": self.target_active_action, "reward_total": self.reward_total,
                "causal_progress": self.causal_progress, "teacher_record_ref": self.teacher_record_ref}


def build_teacher_view(state: RPPhysicalStateV1, *, target_active_action: np.ndarray,
                       causal_progress: float, reward_total: float | None = None,
                       teacher_record_ref: str | None = None) -> RPTeacherView:
    target = np.asarray(target_active_action, dtype=np.float32) * state.mask[:, None]
    view = RPTeacherView(state.state_sha256(), torch.as_tensor(target), float(causal_progress),
                         reward_total, teacher_record_ref,
                         _cache_key("teacher", state.state_sha256(), {"cp": float(causal_progress)}))
    assert_no_future(view.to_payload(), view="teacher")
    return view


def require_actor_shape(view: RPActorView, n_direction_basis: int = N_DIRECTION_BASIS) -> None:
    if view.atom_scalars.shape[1] != len(ATOM_SCALARS) or view.global_scalars.shape[1] != len(GLOBAL_SCALARS):
        raise RPViewError("VIEW_SHAPE", "actor scalar blocks have unexpected widths")
    if view.active_mask.shape[0] != view.xyz.shape[0]:
        raise RPActionError("MASK_SHAPE", "active_mask must be [N]")


__all__ = [
    "ACTOR_FORBIDDEN_FIELDS", "ATOM_SCALARS", "CRITIC_FORBIDDEN_FIELDS", "ENERGY_REFERENCE_ALLOWED",
    "GLOBAL_SCALARS", "QUALITY_FLAGS", "TEACHER_PRIVILEGED_FIELDS", "VIEW_NAMES",
    "RPActorView", "RPCriticView", "RPTeacherView", "RPViewError", "assert_no_future",
    "build_actor_view", "build_critic_view", "build_teacher_view", "element_scalars",
    "require_actor_shape",
]
