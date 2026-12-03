"""Causal (prefix-only) trajectory -> IRC anchor alignment (V7.0 §3.3).

``align_prefix`` uses **only the frames up to time ``t``**: the anchor of
frame ``t`` is searched in a forward window around the anchor of frame
``t-1`` (plus a small allowed backtrack) and may advance by at most the
jump limit.  Nothing after ``t`` is read, so the result for every step is
identical whatever happens later in the episode.

Progress definitions (both in ``[0, 1]`` arc-length units):

* ``progress_signed[t]`` -- the capped anchor level; it may decrease by at
  most ``backtrack`` per step (small signed retreat).
* ``progress[t]`` -- the monotone anchor level: running maximum of the
  signed level, so a retreat never inflates progress (``>= 0`` increments).

Frame ``0`` has no previous anchor: it is searched on the full curve.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from pes2ts_core.evaluation.irc_curve import IRCCurve

__all__ = [
    "CAUSAL_ALIGNMENT_VERSION",
    "CausalAlignment",
    "CausalAlignmentConfig",
    "CausalAlignmentError",
    "TrajectoryView",
    "align_prefix",
    "as_trajectory",
]

CAUSAL_ALIGNMENT_VERSION: Final[str] = "causal_align_v1"


class CausalAlignmentError(ValueError):
    """Typed rejection for malformed trajectory prefixes."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class CausalAlignmentConfig:
    """Frozen first-round causal search parameters (plan §3.3)."""

    window: float = 0.05      # forward search window around the previous anchor
    jump: float = 0.02        # maximum anchor advance per step
    backtrack: float = 0.02   # maximum anchor retreat per step (signed progress)
    n_grid: int = 21
    n_refine: int = 12
    version: str = CAUSAL_ALIGNMENT_VERSION

    def __post_init__(self) -> None:
        if not (0.0 < self.window <= 1.0 and 0.0 < self.jump <= self.window + 1e-12
                and 0.0 <= self.backtrack <= 1.0):
            raise CausalAlignmentError("CONFIG_INVALID",
                                       "need 0 < jump <= window <= 1 and 0 <= backtrack <= 1")


@dataclass(frozen=True, slots=True)
class TrajectoryView:
    """Minimal trajectory view: ``xyz`` ``[T, N, 3]``, ``mask`` ``[N]`` bool.

    Optional per-transition bookkeeping (``T - 1`` entries): ``step_cost``
    (gradient calls incl. retries, default 1 per step) and ``step_status``
    (physics status of the frame the transition ends on).
    """

    xyz: np.ndarray
    mask: np.ndarray
    atomic_numbers: tuple[int, ...] | None = None
    step_cost: np.ndarray | None = None
    step_status: tuple[str, ...] | None = None

    @property
    def n_steps(self) -> int:
        """Number of frames ``T`` (transitions = ``T - 1``)."""
        return int(self.xyz.shape[0])

    @property
    def n_atoms(self) -> int:
        return int(self.xyz.shape[1])


def _status_of(state: object) -> str | None:
    for name in ("physics_quality", "step_status", "status"):
        value = getattr(state, name, None)
        if isinstance(value, str):
            return value
    return None


def _cost_of(state: object) -> float | None:
    for name in ("n_gradient_eval", "step_cost", "gradient_calls"):
        value = getattr(state, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    budget = getattr(state, "budget_remaining", None)
    if budget is not None and hasattr(budget, "gradient_calls"):
        return float(budget.gradient_calls)
    return None


def as_trajectory(obj: object) -> TrajectoryView:
    """Accept ``[T,N,3]`` arrays, state sequences or ``{"xyz", "active_mask"}`` mappings.

    State objects are duck-typed (``.xyz`` + ``.mask`` / ``.active_mask``), so
    :class:`~pes2ts_core.contracts.rp_actions.RPPhysicalStateV1` works without
    importing the contracts here.  A bare array has every atom active.
    Recognized optional mapping keys: ``atomic_numbers``, ``step_cost``,
    ``step_status``.
    """
    mask: np.ndarray | None = None
    numbers: tuple[int, ...] | None = None
    cost: object = None
    status: object = None
    if isinstance(obj, TrajectoryView):
        return obj
    if isinstance(obj, Mapping):
        frames = obj.get("xyz", obj.get("frames"))
        mask = obj.get("active_mask", obj.get("mask"))
        numbers = obj.get("atomic_numbers")
        cost = obj.get("step_cost")
        status = obj.get("step_status")
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) \
            and len(obj) > 0 and hasattr(obj[0], "xyz"):
        states = list(obj)
        frames = np.stack([np.asarray(st.xyz, dtype=np.float64) for st in states])
        first = states[0]
        mask = getattr(first, "mask", None)
        if mask is None:
            mask = getattr(first, "active_mask", None)
        numbers = getattr(first, "atomic_numbers", None)
        cost = [c for c in (_cost_of(st) for st in states[1:])] if len(states) > 1 else None
        status = [s for s in (_status_of(st) for st in states[1:])] if len(states) > 1 else None
    else:
        frames = obj
    xyz = np.asarray(frames, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[0] < 1 or xyz.shape[1] < 2 or xyz.shape[2] != 3:
        raise CausalAlignmentError("TRAJECTORY_SHAPE", f"need [T>=1,N>=2,3], got {xyz.shape}")
    if not bool(np.all(np.isfinite(xyz))):
        raise CausalAlignmentError("TRAJECTORY_NONFINITE", "trajectory has non-finite frames")
    if mask is None:
        mask = np.ones(xyz.shape[1], dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (xyz.shape[1],) or not bool(mask.any()):
        raise CausalAlignmentError("MASK_INVALID", f"active_mask must be [N]={xyz.shape[1]}, non-empty")
    if numbers is not None:
        numbers = tuple(int(z) for z in numbers)
    step_cost = None if cost is None else np.asarray(cost, dtype=np.float64)
    step_status = None if status is None else tuple(str(s) for s in status)
    for name, extra in (("step_cost", step_cost), ("step_status", step_status)):
        if extra is not None and len(extra) != xyz.shape[0] - 1:
            raise CausalAlignmentError("TRAJECTORY_SHAPE", f"{name} must have T-1={xyz.shape[0] - 1} entries")
    return TrajectoryView(xyz, mask, numbers, step_cost, step_status)


@dataclass(frozen=True, slots=True)
class CausalAlignment:
    """Per-frame causal anchors of one prefix."""

    progress: np.ndarray         # (T,) monotone anchor level
    progress_signed: np.ndarray  # (T,) capped anchor level (small retreats allowed)
    rmsd: np.ndarray             # (T,) aligned RMSD (Å) at the anchor
    config: CausalAlignmentConfig
    version: str = CAUSAL_ALIGNMENT_VERSION

    @property
    def increments(self) -> np.ndarray:
        """``progress[t] - progress[t-1]`` (``>= 0``), first frame ``0``."""
        return np.concatenate([[0.0], np.diff(self.progress)])

    @property
    def signed_increments(self) -> np.ndarray:
        return np.concatenate([[0.0], np.diff(self.progress_signed)])

    @property
    def final(self) -> float:
        return float(self.progress[-1])


def align_anchor(curve: IRCCurve, xyz: np.ndarray, mask: np.ndarray, s_prev: float | None,
                 config: CausalAlignmentConfig) -> tuple[float, float]:
    """Anchor of one frame given the previous anchor level (``None`` = free search)."""
    if s_prev is None:
        return curve.project(xyz, mask, n_grid=max(config.n_grid * 5, 101),
                             n_refine=config.n_refine)
    s_raw, rmsd = curve.project(xyz, mask, s_lo=s_prev - config.backtrack,
                                s_hi=s_prev + config.window, n_grid=config.n_grid,
                                n_refine=config.n_refine)
    # Jump limit: the anchor may advance at most ``jump`` and retreat at most ``backtrack``.
    s_capped = float(np.clip(s_raw, max(0.0, s_prev - config.backtrack), s_prev + config.jump))
    return s_capped, rmsd


def align_prefix(curve: IRCCurve, prefix: object,
                 config: CausalAlignmentConfig | None = None) -> CausalAlignment:
    """Causal anchors of every frame of ``prefix`` (frames ``0..t`` only)."""
    cfg = config or CausalAlignmentConfig()
    traj = as_trajectory(prefix)
    if traj.n_atoms != curve.n_atoms:
        raise CausalAlignmentError("ATOM_COUNT_MISMATCH",
                                   f"trajectory N={traj.n_atoms} != curve N={curve.n_atoms}")
    signed = np.empty(traj.n_steps)
    mono = np.empty(traj.n_steps)
    rmsd = np.empty(traj.n_steps)
    s_prev: float | None = None
    running_max = 0.0
    for t in range(traj.n_steps):
        s_t, r_t = align_anchor(curve, traj.xyz[t], traj.mask, s_prev, cfg)
        signed[t] = s_t
        running_max = max(running_max, s_t)
        mono[t] = running_max
        rmsd[t] = r_t
        s_prev = s_t
    return CausalAlignment(mono, signed, rmsd, cfg)
