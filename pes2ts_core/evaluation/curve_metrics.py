"""Curve metrics, step teacher and trajectory scoring (V7.0 §3.4, §5).

Frozen Wave 0 signatures (``pes2ts_core.contracts.rp_frozen``)::

    teacher_at_step(reference, trajectory_prefix, *, alignment) -> RPTeacherRecordV1
    score_trajectory(trajectory, reference, *, alignment) -> RPCurveScoreV1 payload

Per transition ``t -> t+1`` the effective displacement is the raw frame step
``R_{t+1} - R_t`` in the environment frame; the teacher vector is SO(3)
equivariant and translation invariant, so every metric is rigid-invariant.
First-round metrics use uniform Cartesian weights (plan §3.1); mass weighting
lives only in the arc length.

Step record semantics: ``target_*`` is the teacher issued **at the current
frame** (input of the next action); ``direction/flow/spectator/reward_*``
evaluate the transition that **ended** at the current frame against the
teacher issued for it (all zero for the first frame).  Rewards follow §5.1
with the §5.2 weights frozen in :class:`RPTeacherConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Final

import numpy as np

from pes2ts_core.contracts.rp_records import RPTeacherRecordV1
from pes2ts_core.evaluation.causal_alignment import (
    CausalAlignmentConfig,
    CausalAlignmentError,
    TrajectoryView,
    align_prefix,
    as_trajectory,
)
from pes2ts_core.evaluation.global_alignment import GlobalAlignmentConfig, align_trajectory
from pes2ts_core.evaluation.irc_curve import IRCCurve, IRCCurveBundle
from pes2ts_core.evaluation.vector_field import (
    ACTION_CAP_A,
    DEFAULT_H_S,
    DEFAULT_KAPPA,
    TeacherField,
    teacher_field,
)

__all__ = [
    "CURVE_SCORE_SCHEMA_VERSION",
    "EPS",
    "RPTeacherConfig",
    "STEP_CONVERGED",
    "STEP_SOFT",
    "TEACHER_VERSION",
    "TEACHER_CONFIG",
    "cosine_weighted",
    "direction_score",
    "flow_error",
    "score_trajectory",
    "spectator_error",
    "teacher_at_step",
]

CURVE_SCORE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_curve_score_v1"
TEACHER_VERSION: Final[str] = "rp_teacher_v1"
STEP_CONVERGED: Final[str] = "CONVERGED"
STEP_SOFT: Final[str] = "MAXITER_SOFT"
EPS: Final[float] = 1e-12


@dataclass(frozen=True, slots=True)
class RPTeacherConfig:
    """Reward / teacher coefficients, frozen first-round defaults (plan §5.1-§5.2)."""

    spec: str = "rp_teacher_spec_v1"
    # §5.2 table (lines 197-200)
    w_direction: float = 1.00        # w_d
    w_progress: float = 1.00         # w_p
    w_cost: float = 0.20             # w_c
    w_failure: float = 2.00          # w_f
    w_terminal_coverage: float = 1.00  # w_T
    w_terminal_flow: float = 0.50    # w_g
    w_backtrack: float = 0.50        # w_b
    # §5.1 failure term (line 185) and scales
    fail_soft: float = 0.1           # MAXITER_SOFT
    fail_hard: float = 1.0           # HARD_FAIL
    kappa: float = DEFAULT_KAPPA     # §3.2 (line 114)
    hs: float = DEFAULT_H_S          # §3.2 look-ahead (line 123)
    d0: float = 0.08                 # Å, flow normalization (line 212) / initial displacement (line 87)
    action_cap: float = ACTION_CAP_A  # Å per component (line 88)
    l_max: float = 0.08              # Å, direction reward length cap (PLACEHOLDER: §5.1 says
    #                                 #  l_max comes from the Frozen-BC train rollout quantile)
    c_ref: float = 1.0               # gradient calls per step (PLACEHOLDER: §5.1 C_ref from Frozen-BC)


TEACHER_CONFIG: Final[RPTeacherConfig] = RPTeacherConfig()


def cosine_weighted(delta: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    """Weighted cosine between ``[N,3]`` arrays; ``0.0`` on a zero denominator."""
    d = (weights[:, None] * delta).ravel()
    v = (weights[:, None] * target).ravel()
    denom = float(np.linalg.norm(d) * np.linalg.norm(v))
    return 0.0 if denom <= EPS else float(np.dot(d, v) / denom)


def _sq(delta: np.ndarray, weights: np.ndarray) -> float:
    return float((weights[:, None] * delta ** 2).sum())


def direction_score(delta: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    """Length-weighted mean cosine of one transition (``cos_W``)."""
    return cosine_weighted(delta, target, weights)


def flow_error(delta: np.ndarray, target_action: np.ndarray, weights: np.ndarray, d0: float = 0.08) -> float:
    """``||delta - a*||^2_W / (K d0^2)`` with ``K`` the number of weighted atoms."""
    k = int(weights.sum())
    return 0.0 if k == 0 else _sq(delta - target_action, weights) / (k * d0 ** 2)


def spectator_error(delta: np.ndarray, weights: np.ndarray, d0: float = 0.08) -> float:
    """``||delta_spec||^2 / (K_spec d0^2)``: the teacher spectator component is zero."""
    return flow_error(delta, np.zeros_like(delta), weights, d0)


def _check_identity(curve: IRCCurve, traj: TrajectoryView) -> None:
    if traj.n_atoms != curve.n_atoms:
        raise CausalAlignmentError("ATOM_COUNT_MISMATCH",
                                   f"trajectory N={traj.n_atoms} != curve N={curve.n_atoms}")
    if traj.atomic_numbers is not None and traj.atomic_numbers != curve.atomic_numbers:
        raise CausalAlignmentError("ATOM_ORDER_MISMATCH", "trajectory atomic numbers differ from the IRC")


def _step_terms(curve: IRCCurve, traj: TrajectoryView, t: int, s_t: float, cfg: RPTeacherConfig,
                prev_field: TeacherField | None,
                progress_increment: float | None) -> tuple[TeacherField, dict[str, float]]:
    """Teacher at frame ``t`` + metrics of the transition ending at ``t``."""
    field = teacher_field(curve, s_t, traj.xyz[t], traj.mask, kappa=cfg.kappa, hs=cfg.hs, cap=cfg.action_cap)
    mask = traj.mask
    act = mask.astype(np.float64)
    spec = (~mask).astype(np.float64)
    terms = dict.fromkeys(("step_length", "direction_score", "flow_error", "spectator_error",
                           "reward_direction", "reward_progress", "reward_cost", "reward_failure",
                           "reward_total"), 0.0)
    if prev_field is not None:
        # v* is already expressed in the current (environment) frame (SO(3)
        # equivariant), so the raw frame step is compared to it directly.
        delta = traj.xyz[t] - traj.xyz[t - 1]
        length = float(np.sqrt(_sq(delta, act)))
        cos = cosine_weighted(delta, prev_field.target_displacement, act)
        l_ref = curve.cartesian_arc_length
        cost = 1.0 if traj.step_cost is None else float(traj.step_cost[t - 1])
        status = STEP_CONVERGED if traj.step_status is None else traj.step_status[t - 1]
        fail = 0.0 if status == STEP_CONVERGED else (cfg.fail_soft if status == STEP_SOFT else cfg.fail_hard)
        terms["step_length"] = length
        terms["direction_score"] = cos
        terms["flow_error"] = flow_error(delta, prev_field.target_active_action, act, cfg.d0)
        terms["spectator_error"] = spectator_error(delta, spec, cfg.d0)
        terms["reward_direction"] = 0.0 if l_ref <= EPS else min(length, cfg.l_max) / l_ref * cos
        terms["reward_progress"] = 0.0 if progress_increment is None else progress_increment
        terms["reward_cost"] = cost / cfg.c_ref
        terms["reward_failure"] = fail
        terms["reward_total"] = (cfg.w_direction * terms["reward_direction"]
                                 + cfg.w_progress * terms["reward_progress"]
                                 - cfg.w_cost * terms["reward_cost"] - cfg.w_failure * fail)
    return field, terms


def _record(bundle: IRCCurveBundle, causal, t: int, field: TeacherField, terms: dict[str, float],
            alignment_version: str) -> RPTeacherRecordV1:
    return RPTeacherRecordV1(
        reference_irc_id=bundle.reference_irc_id,
        reference_arc_length=bundle.arc_length,
        causal_progress=float(causal.progress[t]),
        causal_progress_signed=float(causal.progress_signed[t]),
        global_aligned_progress=None,
        target_displacement=field.target_displacement,
        target_active_action=field.target_active_action,
        direction_score=terms["direction_score"],
        flow_error=terms["flow_error"],
        spectator_error=terms["spectator_error"],
        reward_direction=terms["reward_direction"],
        reward_progress=terms["reward_progress"],
        reward_cost=terms["reward_cost"],
        reward_failure=terms["reward_failure"],
        reward_total=terms["reward_total"],
        terminal_reward=None,
        teacher_version=TEACHER_VERSION,
        alignment_version=alignment_version,
        reference_access_log_ref=bundle.reference_access_log_ref,
    )


def teacher_at_step(reference: IRCCurveBundle, trajectory_prefix: object, *,
                    alignment: CausalAlignmentConfig) -> RPTeacherRecordV1:
    """Teacher side-channel for the last frame of ``trajectory_prefix`` (causal)."""
    cfg = TEACHER_CONFIG
    traj = as_trajectory(trajectory_prefix)
    _check_identity(reference.curve, traj)
    causal = align_prefix(reference.curve, traj, alignment)
    t = traj.n_steps - 1
    prev_field = None
    s_prev = 0.0
    if t >= 1:
        prev_field = teacher_field(reference.curve, float(causal.progress_signed[t - 1]), traj.xyz[t - 1],
                                   traj.mask, kappa=cfg.kappa, hs=cfg.hs, cap=cfg.action_cap)
        s_prev = float(causal.progress[t - 1])
    field, terms = _step_terms(reference.curve, traj, t, float(causal.progress_signed[t]), cfg,
                               prev_field, None if t == 0 else float(causal.progress[t]) - s_prev)
    return _record(reference, causal, t, field, terms, alignment.version)


def score_trajectory(trajectory: object, reference: IRCCurveBundle, *,
                     alignment: GlobalAlignmentConfig) -> dict[str, object]:
    """Terminal curve score of a complete episode (global monotonic DP alignment)."""
    cfg = TEACHER_CONFIG
    traj = as_trajectory(trajectory)
    curve = reference.curve
    _check_identity(curve, traj)
    global_align = align_trajectory(curve, traj, alignment)
    causal = align_prefix(curve, traj)
    field_prev = None
    rows: list[dict[str, float]] = []
    for t in range(traj.n_steps):
        field, terms = _step_terms(curve, traj, t, float(causal.progress_signed[t]), cfg,
                                   field_prev, None if t == 0 else float(causal.increments[t]))
        if t > 0:
            rows.append(terms)
        field_prev = field
    n = len(rows)
    act = traj.mask.astype(np.float64)

    def mean(key: str) -> float:
        return 0.0 if n == 0 else float(sum(row[key] for row in rows) / n)

    # S_dir = sum_t l_t cos_t / (sum_t l_t + eps)   (plan §3.4)
    total_length = float(sum(row["step_length"] for row in rows))
    s_dir = 0.0 if total_length <= EPS else float(
        sum(row["step_length"] * row["direction_score"] for row in rows)
        / (total_length + EPS))
    return {
        "schema_version": CURVE_SCORE_SCHEMA_VERSION,
        "reference_irc_id": reference.reference_irc_id,
        "teacher_version": TEACHER_VERSION,
        "alignment_version": global_align.version,
        "n_steps": n,
        "arc_length": reference.arc_length,
        "direction_score": s_dir,
        "flow_error": mean("flow_error"),
        "spectator_error": mean("spectator_error"),
        "coverage": global_align.coverage,
        "final_progress": global_align.final_progress,
        "backtracking_distance": global_align.backtracking_distance,
        "global_aligned_progress": [float(v) for v in global_align.progress],
        "causal_progress": [float(v) for v in causal.progress],
        "path_rmsd": 0.0 if traj.n_steps == 0 else float(global_align.rmsd.mean()),
        "reward_terminal": (cfg.w_terminal_coverage * global_align.coverage
                            - cfg.w_terminal_flow * mean("flow_error")
                            - cfg.w_backtrack * global_align.backtracking_distance),
        "reward_total": float(sum(row["reward_total"] for row in rows)),
        "steps": rows,
        "n_active": int(act.sum()),
        "config": _config_payload(cfg),
    }


def _config_payload(cfg: RPTeacherConfig) -> dict[str, float | str]:
    return {f.name: getattr(cfg, f.name) for f in fields(cfg)}
