"""RP-RL Contract v1 -- transition / teacher / episode / cost records (§6).

Frozen, hashable record types for the V7.0 data layer.  Every record is a
plain dataclass with ``to_payload`` (JSON-safe, float32 arrays) and a
``record_sha256`` computed over the canonical payload with the parent record
SHA included, so an episode chain is tamper-evident and resumable.  Missing
values are ``None`` and must carry a reason/mask — never a silent zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Mapping

import numpy as np

from pes2ts_core.contracts.core import TypedContractError
from pes2ts_core.utils.hashing import JSONValue, sha256_bytes, stable_json_dumps

TRANSITION_SCHEMA_VERSION: Final[str] = "pes2ts_rp_transition_v1"
TEACHER_SCHEMA_VERSION: Final[str] = "pes2ts_rp_teacher_v1"
EPISODE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_episode_v1"
COST_SCHEMA_VERSION: Final[str] = "pes2ts_rp_validation_cost_v1"

REFINEMENT_STATES: Final[tuple[str, ...]] = (
    "unattempted", "attempted", "verified_target_ts", "verified_non_target", "failed",
)
CENSORED_REASONS: Final[tuple[str, ...]] = (
    "censored_budget", "censored_host_circuit_breaker", "censored_cancelled", "censored_timeout",
)
CANDIDATE_RULES: Final[tuple[str, ...]] = ("highest_energy", "best_process", "low_gradient_near_peak")
COST_SOURCES: Final[tuple[str | None, ...]] = ("local_orca", "cache", "fake", "unattempted", None)


class RPRecordError(TypedContractError, ValueError):
    """Typed rejection for malformed RP records."""


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise RPRecordError(code, detail)


def canonical_sha256(payload: JSONValue) -> str:
    return sha256_bytes(stable_json_dumps(payload).encode("utf-8"))


def _f32(arr: np.ndarray | None) -> list | None:
    return None if arr is None else np.asarray(arr, dtype=np.float32).astype(float).tolist()


def _finite_or_none(value: float | None, code: str) -> float | None:
    if value is None:
        return None
    if not np.isfinite(value):
        raise RPRecordError(code, "non-finite value")
    return float(value)


@dataclass(frozen=True, slots=True)
class RPTransitionRecordV1:
    """One environment step (contract §6.1).  ``reward_total`` is a reference
    into the teacher side-channel, never part of the Actor tensor."""

    reaction_id: str
    episode_id: str
    step_id: int
    policy_version: str
    physics_version: str
    parent_record_sha256: str | None
    atomic_numbers: tuple[int, ...]
    active_mask: tuple[bool, ...]
    xyz_before: np.ndarray
    action_sampled: np.ndarray
    action_executed: np.ndarray | None
    xyz_proposed: np.ndarray
    xyz_relaxed_raw: np.ndarray | None
    xyz_relaxed_aligned: np.ndarray | None
    delta_xyz_effective: np.ndarray | None
    action_mean_old: np.ndarray
    action_std_old: np.ndarray
    old_log_prob: float | None
    shield_intervened: bool
    shield_code: str
    step_status: str
    orca_status: str | None
    request_ref: str | None
    evidence_ref: str | None
    energy_absolute: float | None = None
    energy_relative: float | None = None
    gradient_raw: np.ndarray | None = None
    partial_charge: np.ndarray | None = None
    partial_charge_mask: np.ndarray | None = None
    wiberg: str | None = None
    process_pred: Mapping[str, JSONValue] | None = None
    n_attempts: int = 1
    n_energy_eval: int | None = None
    n_gradient_eval: int | None = None
    n_orca_iterations: int | None = None
    retry_count: int = 0
    cpu_seconds: float | None = None
    wall_seconds: float | None = None
    terminated: bool = False
    truncated: bool = False
    termination_reason: str | None = None
    censored_reason: str | None = None
    teacher_record_ref: str | None = None
    reward_spec_sha256: str | None = None
    reward_total: float | None = None
    cost_missing_reason: str | None = None
    #: Explicit cost provenance (Integrator ruling 2026-12-03, Agent D request):
    #: "local_orca" | "cache" | "fake" | "unattempted".  Cache hits cost 0 but
    #: keep the producer via ``evidence_ref``.  Never inferred from status text.
    cost_source: str | None = None
    #: Why the physics step failed (Day-2, additive): typed detail of a hard status
    #: such as the MAXITER_SOFT acceptance defect (drift / residual gradient / collision).
    physics_detail: str | None = None

    def __post_init__(self) -> None:
        n = len(self.atomic_numbers)
        _require(n >= 2, "ATOMS_INVALID", "need at least two atoms")
        _require(self.cost_source in COST_SOURCES, "COST_SOURCE_UNKNOWN", f"{self.cost_source!r}")
        _require(len(self.active_mask) == n, "MASK_SHAPE", "active_mask must be [N]")
        for name in ("xyz_before", "action_sampled", "action_mean_old", "action_std_old",
                     "xyz_proposed"):
            arr = getattr(self, name)
            _require(arr.shape == (n, 3), "SHAPE", f"{name} must be [N,3]")
        for name in ("xyz_relaxed_raw", "xyz_relaxed_aligned", "delta_xyz_effective"):
            arr = getattr(self, name)
            _require(arr is None or arr.shape == (n, 3), "SHAPE", f"{name} must be [N,3] or None")
        if self.old_log_prob is None:
            _require(self.shield_intervened and self.shield_code == "REJECT_NONFINITE",
                     "LOGPROB_MISSING", "old_log_prob=None is only valid for REJECT_NONFINITE")
        else:
            _require(np.isfinite(self.old_log_prob), "LOGPROB_NONFINITE", "old_log_prob")
        _require(self.step_id >= 0 and self.n_attempts >= 1 and self.retry_count >= 0,
                 "COUNTS_INVALID", "step_id/n_attempts/retry_count")
        _require(not (self.terminated and self.truncated), "TERM_TRUNCATED_BOTH",
                 "terminated and truncated are mutually exclusive")
        if self.truncated:
            _require(self.censored_reason in CENSORED_REASONS, "CENSORED_REASON_UNKNOWN",
                     f"{self.censored_reason!r} not in {CENSORED_REASONS}")
        if (self.cpu_seconds is None or self.wall_seconds is None) and self.cost_missing_reason is None:
            raise RPRecordError("COST_MISSING", "missing cost needs cost_missing_reason")
        for name in ("cpu_seconds", "wall_seconds", "reward_total", "energy_absolute",
                     "energy_relative"):
            _finite_or_none(getattr(self, name), f"{name.upper()}_NONFINITE")

    def to_payload(self) -> dict[str, JSONValue]:
        payload: dict[str, JSONValue] = {
            "schema_version": TRANSITION_SCHEMA_VERSION,
            "reaction_id": self.reaction_id,
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "policy_version": self.policy_version,
            "physics_version": self.physics_version,
            "parent_record_sha256": self.parent_record_sha256,
            "atomic_numbers": list(self.atomic_numbers),
            "active_mask": list(self.active_mask),
            "xyz_before": _f32(self.xyz_before),
            "action_sampled": _f32(self.action_sampled),
            "action_executed": _f32(self.action_executed),
            "xyz_proposed": _f32(self.xyz_proposed),
            "xyz_relaxed_raw": _f32(self.xyz_relaxed_raw),
            "xyz_relaxed_aligned": _f32(self.xyz_relaxed_aligned),
            "delta_xyz_effective": _f32(self.delta_xyz_effective),
            "action_mean_old": _f32(self.action_mean_old),
            "action_std_old": _f32(self.action_std_old),
            "old_log_prob": None if self.old_log_prob is None else float(self.old_log_prob),
            "shield_intervened": bool(self.shield_intervened),
            "shield_code": self.shield_code,
            "step_status": self.step_status,
            "orca_status": self.orca_status,
            "request_ref": self.request_ref,
            "evidence_ref": self.evidence_ref,
            "energy_absolute": self.energy_absolute,
            "energy_relative": self.energy_relative,
            "gradient_raw": _f32(self.gradient_raw),
            "partial_charge": _f32(self.partial_charge),
            "partial_charge_mask": None if self.partial_charge_mask is None
            else [bool(v) for v in self.partial_charge_mask],
            "wiberg": self.wiberg,
            "process_pred": None if self.process_pred is None else dict(self.process_pred),
            "n_attempts": self.n_attempts,
            "n_energy_eval": self.n_energy_eval,
            "n_gradient_eval": self.n_gradient_eval,
            "n_orca_iterations": self.n_orca_iterations,
            "retry_count": self.retry_count,
            "cpu_seconds": self.cpu_seconds,
            "wall_seconds": self.wall_seconds,
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "termination_reason": self.termination_reason,
            "censored_reason": self.censored_reason,
            "teacher_record_ref": self.teacher_record_ref,
            "reward_spec_sha256": self.reward_spec_sha256,
            "reward_total": self.reward_total,
            "cost_missing_reason": self.cost_missing_reason,
            "cost_source": self.cost_source,
        }
        if self.physics_detail is not None:          # additive Day-2 key (absent on older records)
            payload["physics_detail"] = self.physics_detail
        return payload

    def record_sha256(self) -> str:
        return canonical_sha256(self.to_payload())


@dataclass(frozen=True, slots=True)
class RPTeacherRecordV1:
    """Teacher side-channel for one step (contract §6.2).  ``global_aligned_progress``
    is only produced after the full trajectory is scored."""

    reference_irc_id: str
    reference_arc_length: float
    causal_progress: float
    causal_progress_signed: float
    global_aligned_progress: float | None
    target_displacement: np.ndarray
    target_active_action: np.ndarray
    direction_score: float
    flow_error: float
    spectator_error: float
    reward_direction: float
    reward_progress: float
    reward_cost: float
    reward_failure: float
    reward_total: float
    terminal_reward: float | None
    teacher_version: str
    alignment_version: str
    reference_access_log_ref: str | None
    schema_version: str = TEACHER_SCHEMA_VERSION
    #: Reward schema v2 diagnostics (optional, additive): aligned path distance
    #: at the anchor and the two penalty terms before their weights.
    d_path: float | None = None
    reward_perp: float | None = None
    reward_path: float | None = None

    def __post_init__(self) -> None:
        _require(self.target_displacement.shape == self.target_active_action.shape,
                 "SHAPE", "target_displacement/target_active_action shapes differ")
        for name in ("reference_arc_length", "causal_progress", "causal_progress_signed",
                     "direction_score", "flow_error", "spectator_error", "reward_direction",
                     "reward_progress", "reward_cost", "reward_failure", "reward_total"):
            _finite_or_none(getattr(self, name), f"{name.upper()}_NONFINITE")
        _finite_or_none(self.global_aligned_progress, "GLOBAL_PROGRESS_NONFINITE")
        _finite_or_none(self.terminal_reward, "TERMINAL_REWARD_NONFINITE")
        for name in ("d_path", "reward_perp", "reward_path"):
            _finite_or_none(getattr(self, name), f"{name.upper()}_NONFINITE")

    def to_payload(self) -> dict[str, JSONValue]:
        payload: dict[str, JSONValue] = {
            "schema_version": self.schema_version,
            "reference_irc_id": self.reference_irc_id,
            "reference_arc_length": self.reference_arc_length,
            "causal_progress": self.causal_progress,
            "causal_progress_signed": self.causal_progress_signed,
            "global_aligned_progress": self.global_aligned_progress,
            "target_displacement": _f32(self.target_displacement),
            "target_active_action": _f32(self.target_active_action),
            "direction_score": self.direction_score,
            "flow_error": self.flow_error,
            "spectator_error": self.spectator_error,
            "reward_direction": self.reward_direction,
            "reward_progress": self.reward_progress,
            "reward_cost": self.reward_cost,
            "reward_failure": self.reward_failure,
            "reward_total": self.reward_total,
            "terminal_reward": self.terminal_reward,
            "teacher_version": self.teacher_version,
            "alignment_version": self.alignment_version,
            "reference_access_log_ref": self.reference_access_log_ref,
        }
        for name in ("d_path", "reward_perp", "reward_path"):   # additive v2 keys (absent on v1 records)
            if getattr(self, name) is not None:
                payload[name] = getattr(self, name)
        return payload

    def record_sha256(self) -> str:
        return canonical_sha256(self.to_payload())


@dataclass(frozen=True, slots=True)
class RPEpisodeRecordV1:
    """Episode summary (contract §6.3).  Refinement results default to ``unattempted``."""

    reaction_id: str
    cohort_id: str
    role: str
    episode_id: str
    seed: int
    policy_version: str
    physics_version: str
    reward_spec_sha256: str
    termination_reason: str
    total_steps: int
    total_energy_calls: int
    total_gradient_calls: int
    total_cpu_seconds: float | None
    total_wall_seconds: float | None
    curve_direction_score: float | None = None
    curve_flow_error: float | None = None
    curve_coverage: float | None = None
    backtracking_distance: float | None = None
    candidate_frames: Mapping[str, int] = field(default_factory=dict)
    selected_candidate_rule: str | None = None
    optts_result: str = "unattempted"
    frequency_result: str = "unattempted"
    irc_result: str = "unattempted"
    verified_target_ts: bool | None = None
    cost_complete: bool = True
    censored_reason: str | None = None
    artifact_sha256: str | None = None
    schema_version: str = EPISODE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require(self.total_steps >= 0 and self.total_energy_calls >= 0
                 and self.total_gradient_calls >= 0, "COUNTS_INVALID", "negative counters")
        for name in ("optts_result", "frequency_result", "irc_result"):
            _require(getattr(self, name) in REFINEMENT_STATES, "REFINEMENT_STATE_UNKNOWN",
                     f"{getattr(self, name)!r}")
        _require(self.selected_candidate_rule is None or self.selected_candidate_rule
                 in CANDIDATE_RULES, "CANDIDATE_RULE_UNKNOWN", f"{self.selected_candidate_rule!r}")
        _require(self.verified_target_ts is not False or self.optts_result != "unattempted",
                 "VERIFIED_WITHOUT_ATTEMPT", "verified_target_ts=False needs an attempt")
        if not self.cost_complete:
            _require(self.total_cpu_seconds is None or self.total_wall_seconds is None
                     or self.censored_reason is not None, "COST_INCOMPLETE_REASON",
                     "cost_complete=False needs a censored_reason or null totals")
        for name in ("total_cpu_seconds", "total_wall_seconds", "curve_direction_score",
                     "curve_flow_error", "curve_coverage", "backtracking_distance"):
            _finite_or_none(getattr(self, name), f"{name.upper()}_NONFINITE")

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "reaction_id": self.reaction_id,
            "cohort_id": self.cohort_id,
            "role": self.role,
            "episode_id": self.episode_id,
            "seed": self.seed,
            "policy_version": self.policy_version,
            "physics_version": self.physics_version,
            "reward_spec_sha256": self.reward_spec_sha256,
            "termination_reason": self.termination_reason,
            "total_steps": self.total_steps,
            "total_energy_calls": self.total_energy_calls,
            "total_gradient_calls": self.total_gradient_calls,
            "total_cpu_seconds": self.total_cpu_seconds,
            "total_wall_seconds": self.total_wall_seconds,
            "curve_direction_score": self.curve_direction_score,
            "curve_flow_error": self.curve_flow_error,
            "curve_coverage": self.curve_coverage,
            "backtracking_distance": self.backtracking_distance,
            "candidate_frames": dict(self.candidate_frames),
            "selected_candidate_rule": self.selected_candidate_rule,
            "optts_result": self.optts_result,
            "frequency_result": self.frequency_result,
            "irc_result": self.irc_result,
            "verified_target_ts": self.verified_target_ts,
            "cost_complete": bool(self.cost_complete),
            "censored_reason": self.censored_reason,
            "artifact_sha256": self.artifact_sha256,
        }

    def record_sha256(self) -> str:
        return canonical_sha256(self.to_payload())


@dataclass(frozen=True, slots=True)
class RPValidationCostV1:
    """Per-reaction full-attempt cost roll-up (contract §6.4); mirrors flywheel counters."""

    reaction_id: str
    N_energy: int
    N_gradient: int
    N_Hessian: int
    N_OptTS_trials: int
    cpu_core_hours: float | None       # None only when cost_complete is False
    allocated_core_hours: float | None
    wall_seconds: float | None
    n_episodes: int
    n_retries: int
    n_rejected_actions: int
    n_failed_steps: int
    n_timeouts: int
    n_successes: int
    cache_hits: int = 0
    cost_complete: bool = True
    missing_reason: str | None = None
    schema_version: str = COST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("N_energy", "N_gradient", "N_Hessian", "N_OptTS_trials", "n_episodes",
                     "n_retries", "n_rejected_actions", "n_failed_steps", "n_timeouts",
                     "n_successes", "cache_hits"):
            _require(getattr(self, name) >= 0, "COUNTS_INVALID", f"{name} negative")
        for name in ("cpu_core_hours", "allocated_core_hours", "wall_seconds"):
            value = getattr(self, name)
            if value is None:
                _require(not self.cost_complete, "COST_INVALID",
                         f"{name}=None requires cost_complete=False + missing_reason")
            else:
                _require(np.isfinite(value) and value >= 0.0, "COST_INVALID", name)
        if not self.cost_complete:
            _require(self.missing_reason is not None, "COST_INCOMPLETE_REASON",
                     "cost_complete=False needs missing_reason")

    @property
    def cost_per_success(self) -> float | None:
        """Wall seconds per success; ``None`` with no success or incomplete cost."""
        if self.n_successes == 0 or self.wall_seconds is None:
            return None
        return self.wall_seconds / self.n_successes

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "reaction_id": self.reaction_id,
            "N_energy": self.N_energy,
            "N_gradient": self.N_gradient,
            "N_Hessian": self.N_Hessian,
            "N_OptTS_trials": self.N_OptTS_trials,
            "cpu_core_hours": self.cpu_core_hours,
            "allocated_core_hours": self.allocated_core_hours,
            "wall_seconds": self.wall_seconds,
            "n_episodes": self.n_episodes,
            "n_retries": self.n_retries,
            "n_rejected_actions": self.n_rejected_actions,
            "n_failed_steps": self.n_failed_steps,
            "n_timeouts": self.n_timeouts,
            "n_successes": self.n_successes,
            "cache_hits": self.cache_hits,
            "cost_complete": bool(self.cost_complete),
            "missing_reason": self.missing_reason,
            "cost_per_success": self.cost_per_success,
        }

    def record_sha256(self) -> str:
        return canonical_sha256(self.to_payload())


__all__ = [
    "CANDIDATE_RULES",
    "COST_SOURCES",
    "CENSORED_REASONS",
    "COST_SCHEMA_VERSION",
    "EPISODE_SCHEMA_VERSION",
    "REFINEMENT_STATES",
    "TEACHER_SCHEMA_VERSION",
    "TRANSITION_SCHEMA_VERSION",
    "RPEpisodeRecordV1",
    "RPRecordError",
    "RPTeacherRecordV1",
    "RPTransitionRecordV1",
    "RPValidationCostV1",
    "canonical_sha256",
]
