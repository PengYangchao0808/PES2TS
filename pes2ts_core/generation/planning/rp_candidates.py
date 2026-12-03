"""Deterministic candidate buffer for the V7.0 RP-RL episode.

Records every accepted frame by three frozen rules (``CANDIDATE_RULES``):

* ``highest_energy`` -- the frame has the highest energy seen so far;
* ``best_process``   -- the PROCESS peak probability ``q`` is at/above the
  threshold **and** the frame is a strict local energy maximum **and** its
  gradient norm is at/below the soft tolerance (``q`` alone never qualifies);
* ``low_gradient_near_peak`` -- gradient norm at/below the tolerance and the
  energy within ``energy_window_h`` of the running maximum.

Control events (all deterministic, no randomness):

* ``CANDIDATE_SUBMIT`` -- one rule satisfied for ``consecutive`` accepted
  steps in a row, after a ``min_steps`` guard; the submitted frame is the
  frame on which the streak qualified (first occurrence only).
* ``STAGNATION_STOP`` -- the effective reaction-coordinate change
  ``||delta_xyz_effective[active]||_inf`` stays below ``stagnation_tol_a`` for
  ``stagnation_steps`` consecutive accepted steps (after the min-steps guard).
* fallback -- when an episode ends without a submit, :meth:`fallback` picks
  the highest-energy converged frame with a low gradient, else the
  highest-energy converged frame, else ``None``.

The buffer never reads reference/IRC data; it only consumes
:class:`RPTransitionRecordV1` fields that the Actor may observe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from pes2ts_core.contracts.rp_records import CANDIDATE_RULES, RPTransitionRecordV1

CANDIDATE_BUFFER_VERSION: Final[str] = "rp_candidate_buffer_v1"
ACCEPTED: Final[tuple[str, ...]] = ("CONVERGED", "MAXITER_SOFT")


@dataclass(frozen=True, slots=True)
class RPCandidateConfig:
    """Frozen thresholds (to be calibrated in the V6 loop and written to campaign config)."""

    min_steps: int = 6
    consecutive: int = 3
    process_threshold: float = 0.6
    grad_tol_hartree_bohr: float = 0.02
    energy_window_h: float = 0.02
    stagnation_steps: int = 4
    stagnation_tol_a: float = 0.02

    def __post_init__(self) -> None:
        if self.min_steps < 0 or self.consecutive < 1 or self.stagnation_steps < 1:
            raise ValueError("min_steps >= 0 and consecutive/stagnation_steps >= 1 required")
        if not (0.0 < self.process_threshold <= 1.0):
            raise ValueError("process_threshold must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class RPCandidateEvents:
    rules_hit: tuple[str, ...]
    candidate_submit: bool
    submitted_step_id: int | None
    stagnation: bool
    termination_reason: str | None


@dataclass
class RPCandidateBuffer:
    """Accumulates accepted frames and emits deterministic control events."""

    config: RPCandidateConfig = field(default_factory=RPCandidateConfig)
    candidate_frames: dict[str, int] = field(default_factory=dict)
    frames: list[RPTransitionRecordV1] = field(default_factory=list)
    _streak_rule: str | None = None
    _streak_len: int = 0
    _streak_first_step: int | None = None
    _submitted: int | None = None
    _stagnation_run: int = 0
    _stagnated: bool = False

    @property
    def termination_reason(self) -> str | None:
        if self._submitted is not None:
            return "CANDIDATE_SUBMIT"
        return "STAGNATION_STOP" if self._stagnated else None

    # -- observations -------------------------------------------------------
    @staticmethod
    def _gradient_norm(record: RPTransitionRecordV1) -> float | None:
        if record.gradient_raw is None:
            return None
        return float(np.linalg.norm(np.asarray(record.gradient_raw, dtype=np.float64)))

    @staticmethod
    def _process_q(record: RPTransitionRecordV1) -> float | None:
        pred = record.process_pred
        if not pred:
            return None
        for key in ("q_ts", "q_peak", "process_pred", "q"):
            if key in pred:
                try:
                    value = float(pred[key])  # type: ignore[index]
                except (TypeError, ValueError):
                    return None
                return value if np.isfinite(value) else None
        return None

    def _satisfies(self, record: RPTransitionRecordV1, *, max_energy: float) -> tuple[str, ...]:
        energy = record.energy_absolute
        if energy is None or record.step_status not in ACCEPTED:
            return ()
        gnorm = self._gradient_norm(record)
        q = self._process_q(record)
        hits: list[str] = []
        if not self.frames or energy > max_energy:
            hits.append("highest_energy")
        if (q is not None and q >= self.config.process_threshold and gnorm is not None
                and gnorm <= self.config.grad_tol_hartree_bohr and self._is_local_max(energy)):
            hits.append("best_process")
        if (gnorm is not None and gnorm <= self.config.grad_tol_hartree_bohr
                and max_energy - energy <= self.config.energy_window_h):
            hits.append("low_gradient_near_peak")
        return tuple(h for h in hits if h in CANDIDATE_RULES)

    def _is_local_max(self, energy: float) -> bool:
        if not self.frames:
            return False
        prev = self.frames[-1]
        return prev.energy_absolute is not None and energy > float(prev.energy_absolute)

    # -- control ------------------------------------------------------------
    def observe(self, record: RPTransitionRecordV1) -> RPCandidateEvents:
        if record.step_status not in ACCEPTED:
            return RPCandidateEvents((), False, None, False, self.termination_reason)
        max_energy = max((float(f.energy_absolute) for f in self.frames if f.energy_absolute is not None),
                         default=float("-inf"))
        hits = self._satisfies(record, max_energy=max_energy)
        for rule in hits:
            self.candidate_frames.setdefault(rule, record.step_id)
        # streak: the same rule hit on consecutive accepted steps
        if hits:
            if self._streak_rule in hits and self._streak_len > 0:
                self._streak_len += 1
            else:
                self._streak_rule, self._streak_len, self._streak_first_step = hits[0], 1, record.step_id
        else:
            self._streak_rule, self._streak_len, self._streak_first_step = None, 0, None
        self.frames.append(record)
        if (self._submitted is None and self._streak_rule is not None
                and self._streak_len >= self.config.consecutive
                and record.step_id >= self.config.min_steps):
            self._submitted = record.step_id  # the frame on which the rule fired
        # stagnation on the effective reaction-coordinate change of the core
        motion = self._core_motion(record)
        if motion is not None and motion < self.config.stagnation_tol_a:
            self._stagnation_run += 1
        else:
            self._stagnation_run = 0
        if (not self._stagnated and self._stagnation_run >= self.config.stagnation_steps
                and record.step_id >= self.config.min_steps and self._submitted is None):
            self._stagnated = True
        return RPCandidateEvents(hits, self.termination_reason == "CANDIDATE_SUBMIT",
                                 self._submitted, self._stagnated, self.termination_reason)

    @staticmethod
    def _core_motion(record: RPTransitionRecordV1) -> float | None:
        if record.delta_xyz_effective is None:
            return None
        mask = np.asarray(record.active_mask, dtype=bool)
        return float(np.max(np.abs(np.asarray(record.delta_xyz_effective)[mask]))) if mask.any() else None

    # -- fallback -----------------------------------------------------------
    def fallback(self) -> RPTransitionRecordV1 | None:
        converged = [f for f in self.frames if f.step_status == "CONVERGED" and f.energy_absolute is not None]
        if not converged:
            return None
        low = [f for f in converged
               if (g := self._gradient_norm(f)) is not None and g <= self.config.grad_tol_hartree_bohr]
        pool = low or converged
        return max(pool, key=lambda f: (float(f.energy_absolute), -f.step_id))

    def summary(self) -> dict[str, Any]:
        return {"candidate_frames": dict(sorted(self.candidate_frames.items())),
                "submitted_step_id": self._submitted, "stagnated": self._stagnated,
                "termination_reason": self.termination_reason, "n_frames": len(self.frames)}


__all__ = [
    "ACCEPTED",
    "CANDIDATE_BUFFER_VERSION",
    "RPCandidateBuffer",
    "RPCandidateConfig",
    "RPCandidateEvents",
]
