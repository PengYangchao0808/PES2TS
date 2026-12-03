"""RP chemical Shield -- typed legality check of one sampled MOVE action.

Contract §3.2: a sampled action that (a) is non-finite, (b) has a non-zero
component on a non-core atom, (c) exceeds the per-component cap
(``|a_i,c| > 0.20 Å``) or (d) drives the proposed geometry into a catastrophic
covalent overlap is a **typed rejection**: it is never clamped, never executed
(``action_executed is None``) and its raw sample and ``old_log_prob`` are kept
untouched so the policy gradient stays unbiased.

The collision test reuses the geometry helpers of the direct MDP kernel
(``has_catastrophic_overlap``, covalent-radius sum scaled by 0.45); nothing
else of that module (reward coefficients, terminal logic) is imported.
Pure numpy; no torch, no backend calls.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from pes2ts_core.contracts.rp_actions import (
    MAX_COMPONENT_A,
    SHIELD_OK,
    SHIELD_REJECT_COLLISION,
    SHIELD_REJECT_MASK_MISMATCH,
    SHIELD_REJECT_NONFINITE,
    SHIELD_REJECT_OFF_CORE,
    SHIELD_REJECT_OVER_CAP,
    RPActionError,
    RPActionSpace,
    RPActionV1,
    RPPhysicalStateV1,
    ShieldDecision,
    gaussian_log_prob,
)
from pes2ts_core.generation.planning.direct_mdp import (
    OVERLAP_FACTOR,
    has_catastrophic_overlap,
)

SHIELD_VERSION: Final[str] = "rp_shield_v1"


def _coords_and_numbers(state: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(state, RPPhysicalStateV1):
        return np.asarray(state.xyz, dtype=np.float64), np.asarray(state.atomic_numbers, dtype=int)
    if isinstance(state, dict):
        xyz = np.asarray(state["xyz"], dtype=np.float64)
        z = np.asarray(state["atomic_numbers"], dtype=int)
        return xyz, z
    raise RPActionError("STATE_INVALID", "state must be RPPhysicalStateV1 or a mapping")


def _overlap_pairs(coords: np.ndarray, z: np.ndarray, factor: float) -> list[tuple[int, int]]:
    """Atom pairs closer than ``factor`` times their covalent-radius sum."""
    from pes2ts_core.generation.planning.direct_mdp import _radii_pair, pairwise_distances

    d = pairwise_distances(coords)
    too_close = d < factor * _radii_pair(z)
    np.fill_diagonal(too_close, False)
    return [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(too_close)), strict=True)]


class RPChemicalShield:
    """Stateless legality checker; ``collision_factor`` scales covalent-radius sums."""

    def __init__(self, *, collision_factor: float = OVERLAP_FACTOR) -> None:
        if not (0.0 < collision_factor < 1.0):
            raise RPActionError("SHIELD_CONFIG_INVALID", "collision_factor must be in (0,1)")
        self.collision_factor = float(collision_factor)

    def check(
        self,
        state: Any,
        action_space: RPActionSpace,
        sampled: np.ndarray,
        *,
        mean: np.ndarray | float,
        std: np.ndarray | float,
        previous_xyz: np.ndarray | None = None,
    ) -> ShieldDecision:
        """Return the :class:`ShieldDecision` for ``sampled`` (never clamps)."""
        sampled = np.asarray(sampled)
        mask = action_space.mask
        n = action_space.n_atoms
        if isinstance(state, RPPhysicalStateV1) and tuple(state.active_mask) != tuple(action_space.active_mask):
            return ShieldDecision(False, SHIELD_REJECT_MASK_MISMATCH, None,
                                  "state and action space active masks differ")
        if sampled.shape != (n, 3):
            return ShieldDecision(False, SHIELD_REJECT_MASK_MISMATCH, None,
                                  f"sampled action shape {sampled.shape} != ({n}, 3)")
        sampled = sampled.astype(np.float64, copy=False)
        if not np.all(np.isfinite(sampled)):
            bad = int(np.count_nonzero(~np.isfinite(sampled)))
            return ShieldDecision(False, SHIELD_REJECT_NONFINITE, None,
                                  f"{bad} non-finite action components")
        off_core = (~mask)[:, None] & (sampled != 0.0)
        if np.any(off_core):
            atoms = sorted(int(i) for i in np.flatnonzero(off_core.any(axis=1)))
            return ShieldDecision(False, SHIELD_REJECT_OFF_CORE, None,
                                  f"non-core atoms carry action: {atoms}")
        cap = np.float32(action_space.max_component_a)  # archive precision: 0.2f must not exceed 0.2
        over = np.abs(sampled.astype(np.float32)) > cap
        if np.any(over):
            worst = float(np.max(np.abs(sampled[over])))  # off-core components are already zero here
            return ShieldDecision(False, SHIELD_REJECT_OVER_CAP, None,
                                  f"|component| {worst:.6f} Å > cap {cap} Å")
        xyz, z = _coords_and_numbers(state)
        proposed = xyz + sampled
        if not np.all(np.isfinite(proposed)):
            return ShieldDecision(False, SHIELD_REJECT_NONFINITE, None, "proposed geometry non-finite")
        pairs = _overlap_pairs(proposed, z, self.collision_factor) \
            if has_catastrophic_overlap(proposed, z, factor=self.collision_factor) else []
        if pairs:
            pre = _overlap_pairs(xyz, z, self.collision_factor) if previous_xyz is None else \
                _overlap_pairs(np.asarray(previous_xyz, dtype=np.float64), z, self.collision_factor)
            note = " (already present in parent frame)" if set(pairs) <= set(pre) else ""
            return ShieldDecision(False, SHIELD_REJECT_COLLISION, None,
                                  f"catastrophic overlap {pairs[:4]}{note}")
        _ = (mean, std)  # density inputs are not used for legality; old_log_prob stays untouched
        return ShieldDecision(True, SHIELD_OK, sampled.copy(),
                              f"legal; max |component| {float(np.max(np.abs(sampled))):.6f} Å")


def shield_action(
    state: Any,
    action_space: RPActionSpace,
    sampled: np.ndarray,
    *,
    mean: np.ndarray | float,
    std: np.ndarray | float,
    previous_xyz: np.ndarray | None = None,
) -> ShieldDecision:
    """Convenience wrapper around :class:`RPChemicalShield` (default factor)."""
    return RPChemicalShield().check(state, action_space, sampled, mean=mean, std=std,
                                    previous_xyz=previous_xyz)


def decide_action(
    state: RPPhysicalStateV1,
    action_space: RPActionSpace,
    sampled: np.ndarray,
    *,
    mean: np.ndarray | float,
    std: np.ndarray | float,
    previous_xyz: np.ndarray | None = None,
    shield: RPChemicalShield | None = None,
) -> RPActionV1:
    """Shield + record: build the :class:`RPActionV1` with an untouched ``old_log_prob``."""
    sampled = np.asarray(sampled)
    n = action_space.n_atoms
    if sampled.shape != (n, 3):
        raise RPActionError("ACTION_SHAPE", f"sampled must be [{n},3], got {sampled.shape}")
    mean_arr = np.broadcast_to(np.asarray(mean, dtype=np.float32), (n, 3)).copy()
    std_arr = np.broadcast_to(np.asarray(std, dtype=np.float32), (n, 3)).copy()
    decision = (shield or RPChemicalShield()).check(state, action_space, sampled, mean=mean_arr,
                                                   std=std_arr, previous_xyz=previous_xyz)
    if decision.legal and decision.action_executed is None:
        raise RPActionError("SHIELD_INCONSISTENT", "legal decision without an executed action")
    old_log_prob: float | None = None
    if decision.shield_code != SHIELD_REJECT_NONFINITE:
        old_log_prob = gaussian_log_prob(sampled, mean_arr, std_arr, action_space.component_mask)
    return RPActionV1(
        action_sampled=sampled.astype(np.float32),
        action_mean_old=mean_arr,
        action_std_old=std_arr,
        old_log_prob=old_log_prob,
        action_executed=None if decision.action_executed is None
        else np.asarray(decision.action_executed, dtype=np.float32),
        shield_intervened=not decision.legal,
        shield_code=decision.shield_code,
        active_mask=action_space.active_mask,
        action_space_sha256=action_space.action_space_sha256,
    )


#: Default per-component cap exposed for callers that build action spaces by hand.
DEFAULT_CAP_A: Final[float] = MAX_COMPONENT_A

__all__ = [
    "DEFAULT_CAP_A",
    "SHIELD_VERSION",
    "RPChemicalShield",
    "decide_action",
    "shield_action",
]
