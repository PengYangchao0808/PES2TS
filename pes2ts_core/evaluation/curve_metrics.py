"""Curve metrics, step teacher and trajectory scoring (V7.0 §3.4, §5; Day-2 reward v2).

Frozen Wave 0 signatures (``pes2ts_core.contracts.rp_frozen``)::

    teacher_at_step(reference, trajectory_prefix, *, alignment) -> RPTeacherRecordV1
    score_trajectory(trajectory, reference, *, alignment) -> RPCurveScoreV1 payload

Per transition ``t -> t+1`` the effective displacement is the raw frame step
``R_{t+1} - R_t`` in the environment frame; the teacher vector is SO(3)
equivariant and translation invariant, so every metric is rigid-invariant.

Reward schema v2 (owner ruling 2026-12-05, anti-hacking)::

    r_t = w_progress * dp - w_perp * |dq_perp|^2 / l_ref^2
          - w_path * min(d_path^2 / d_ref^2, path_cap) - r_phys - c_step

* ``dp``: SIGNED local-window anchor change ``p_{t+1} - p_t`` (retreats are
  negative; the monotone running maximum is never rewarded);
* ``dq_perp``: part of the active-atom step orthogonal to the teacher vector
  ``v*`` issued for the transition (``v*`` already bends back toward the path);
* ``d_path``: aligned RMSD to the reference path at the new anchor;
* ``r_phys``: ``maxiter_soft_penalty`` on a ``MAXITER_SOFT`` step, else 0.

The independent cosine direction reward is REMOVED (``w_direction = 0``;
``direction_score`` / ``reward_direction`` are pure monitors).  Terminal terms
are added once by the rollout (:func:`terminal_reward`): ``-physical_abort_penalty``
on ``PHYSICAL_ABORT``; ``success_bonus`` only with an explicit verified-TS
criterion (none in V7.0, so 0).  Scales ``l_max`` / ``l_ref`` / ``d_ref`` /
``c_ref`` are frozen in ``config/registry/rp_reward_scales_v1.json``.

Step record semantics: ``target_*`` is the teacher issued **at the current
frame** (input of the next action); ``direction/flow/spectator/reward_*``
evaluate the transition that **ended** at the current frame against the
teacher issued for it (all zero for the first frame).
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
    "step_reward",
    "step_teacher",
    "teacher_at_step",
    "terminal_reward",
]

CURVE_SCORE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_curve_score_v1"
TEACHER_VERSION: Final[str] = "rp_teacher_v2"
STEP_CONVERGED: Final[str] = "CONVERGED"
STEP_SOFT: Final[str] = "MAXITER_SOFT"
EPS: Final[float] = 1e-12
#: Step-record keys produced by :func:`step_reward` (+ ``step_length``).
TERM_NAMES: Final[tuple[str, ...]] = (
    "step_length", "direction_score", "reward_direction", "reward_progress", "reward_perp", "reward_path",
    "reward_cost", "reward_failure", "reward_total")


@dataclass(frozen=True, slots=True)
class RPTeacherConfig:
    """Anti-hacking reward schema v2 + teacher-field constants (see module docstring)."""

    spec: str = "rp_teacher_spec_v2"
    w_progress: float = 10.0            # w_p
    w_perp: float = 0.10                # w_perp
    w_path: float = 0.05                # w_d
    path_cap: float = 4.0
    c_step: float = 0.02
    maxiter_soft_penalty: float = 0.10  # r_phys on a MAXITER_SOFT step
    physical_abort_penalty: float = 10.0  # terminal, subtracted on PHYSICAL_ABORT (Day-2 max tightening)
    success_bonus: float = 0.0          # no verified-TS criterion in V7.0 (L10 decoupled)
    w_direction: float = 0.0            # independent cosine reward removed (monitor only)
    # frozen scales: config/registry/rp_reward_scales_v1.json (train-split Frozen-BC transfers)
    l_max: float = 0.08                 # Å (owner ruling)
    l_ref: float = 0.1535408972020069   # Å, P50 active-atom effective step length
    d_ref: float = 0.47718275492367995  # Å, P50 aligned path distance (anchor RMSD)
    c_ref: float = 6.0                  # gradient calls per step (P50; cost monitor normaliser)
    # teacher field (§3.2)
    kappa: float = DEFAULT_KAPPA
    hs: float = DEFAULT_H_S
    d0: float = 0.08                    # Å, flow-error normalisation
    action_cap: float = ACTION_CAP_A    # Å per component
    # terminal report monitors (score_trajectory; NOT part of the RL return)
    w_terminal_coverage: float = 1.00
    w_terminal_flow: float = 0.50
    w_backtrack: float = 0.50

    def __post_init__(self) -> None:
        if self.w_direction != 0.0:
            raise ValueError("reward v2: the independent direction reward must stay disabled (w_direction == 0)")
        if min(self.l_max, self.l_ref, self.d_ref, self.c_ref) <= 0.0:
            raise ValueError("reward v2: scales l_max/l_ref/d_ref/c_ref must be positive")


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


def step_reward(*, delta: np.ndarray, active: np.ndarray, target_displacement: np.ndarray,
                progress_increment: float, path_distance: float | None, status: str | None,
                cost: float | None, cfg: RPTeacherConfig) -> dict[str, float]:
    """Five-term anti-hacking step reward v2 from raw quantities (pure function).

    ``delta`` is the raw frame step ``R_{t+1} - R_t``, ``active`` the bool ``[N]``
    active core, ``target_displacement`` the teacher vector issued for this
    transition, ``progress_increment`` the SIGNED anchor change, ``path_distance``
    the aligned RMSD at the new anchor, ``status`` the physics status of the step
    and ``cost`` its gradient calls (monitor only, never weighted).
    """
    act = np.asarray(active, dtype=np.float64)
    step = act[:, None] * np.asarray(delta, dtype=np.float64)
    target = act[:, None] * np.asarray(target_displacement, dtype=np.float64)
    norm_t = float(np.sqrt((target ** 2).sum()))
    perp = step if norm_t <= EPS else step - float((step * target).sum()) / norm_t ** 2 * target
    soft = cfg.maxiter_soft_penalty if status == STEP_SOFT else 0.0
    d_path = 0.0 if path_distance is None else float(path_distance)
    length = float(np.sqrt((step ** 2).sum()))
    cos = cosine_weighted(delta, target_displacement, act)
    terms: dict[str, float] = {
        "step_length": length,
        "direction_score": cos,
        "reward_direction": min(length, cfg.l_max) / cfg.l_max * cos,      # monitor only
        "reward_progress": float(progress_increment),
        "reward_perp": float((perp ** 2).sum()) / cfg.l_ref ** 2,
        "reward_path": min(d_path ** 2 / cfg.d_ref ** 2, cfg.path_cap),
        "reward_cost": (1.0 if cost is None else float(cost)) / cfg.c_ref,  # monitor only
        "reward_failure": soft,
    }
    terms["reward_total"] = (cfg.w_progress * terms["reward_progress"]
                             + cfg.w_direction * terms["reward_direction"]
                             - cfg.w_perp * terms["reward_perp"] - cfg.w_path * terms["reward_path"]
                             - soft - cfg.c_step)
    return terms


def terminal_reward(termination_reason: str | None, cfg: RPTeacherConfig = TEACHER_CONFIG, *,
                    success: bool = False) -> float:
    """Terminal term, added once to the last transition of an episode."""
    if termination_reason == "PHYSICAL_ABORT":
        return -abs(float(cfg.physical_abort_penalty))
    return float(cfg.success_bonus) if success else 0.0


def _step_terms(curve: IRCCurve, traj: TrajectoryView, t: int, s_t: float, cfg: RPTeacherConfig,
                prev_field: TeacherField | None, progress_increment: float | None,
                path_distance: float | None) -> tuple[TeacherField, dict[str, float]]:
    """Teacher at frame ``t`` + metrics of the transition ending at ``t``."""
    field = teacher_field(curve, s_t, traj.xyz[t], traj.mask, kappa=cfg.kappa, hs=cfg.hs, cap=cfg.action_cap)
    act = traj.mask.astype(np.float64)
    spec = (~traj.mask).astype(np.float64)
    terms: dict[str, float] = dict.fromkeys((*TERM_NAMES, "flow_error", "spectator_error"), 0.0)
    if prev_field is not None:
        # v* is already expressed in the current (environment) frame (SO(3)
        # equivariant), so the raw frame step is compared to it directly.
        delta = traj.xyz[t] - traj.xyz[t - 1]
        terms.update(step_reward(
            delta=delta, active=traj.mask, target_displacement=prev_field.target_displacement,
            progress_increment=0.0 if progress_increment is None else progress_increment,
            path_distance=path_distance, status=None if traj.step_status is None else traj.step_status[t - 1],
            cost=None if traj.step_cost is None else float(traj.step_cost[t - 1]), cfg=cfg))
        terms["flow_error"] = flow_error(delta, prev_field.target_active_action, act, cfg.d0)
        terms["spectator_error"] = spectator_error(delta, spec, cfg.d0)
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
        d_path=None if t == 0 else terms.get("d_path"),
        reward_perp=None if t == 0 else terms["reward_perp"],
        reward_path=None if t == 0 else terms["reward_path"],
    )


def step_teacher(reference: IRCCurveBundle, trajectory_prefix: object, *,
                 alignment: CausalAlignmentConfig, config: RPTeacherConfig) -> RPTeacherRecordV1:
    """Configurable teacher side-channel for the last frame of ``trajectory_prefix`` (causal).

    The progress term is the SIGNED local-window anchor increment (retreats are
    negative); ``d_path`` is the aligned RMSD at the new anchor.
    """
    traj = as_trajectory(trajectory_prefix)
    _check_identity(reference.curve, traj)
    causal = align_prefix(reference.curve, traj, alignment)
    t = traj.n_steps - 1
    prev_field, s_prev = None, 0.0
    if t >= 1:
        prev_field = teacher_field(reference.curve, float(causal.progress_signed[t - 1]), traj.xyz[t - 1],
                                   traj.mask, kappa=config.kappa, hs=config.hs, cap=config.action_cap)
        s_prev = float(causal.progress_signed[t - 1])
    field, terms = _step_terms(reference.curve, traj, t, float(causal.progress_signed[t]), config, prev_field,
                               None if t == 0 else float(causal.progress_signed[t]) - s_prev,
                               float(causal.rmsd[t]))
    terms["d_path"] = float(causal.rmsd[t])
    return _record(reference, causal, t, field, terms, alignment.version)


def teacher_at_step(reference: IRCCurveBundle, trajectory_prefix: object, *,
                    alignment: CausalAlignmentConfig) -> RPTeacherRecordV1:
    """Teacher side-channel for the last frame of ``trajectory_prefix`` (frozen signature)."""
    return step_teacher(reference, trajectory_prefix, alignment=alignment, config=TEACHER_CONFIG)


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
    s_prev = 0.0
    for t in range(traj.n_steps):
        field, terms = _step_terms(curve, traj, t, float(causal.progress_signed[t]), cfg, field_prev,
                                   None if t == 0 else float(causal.progress_signed[t]) - s_prev,
                                   float(causal.rmsd[t]))
        terms["d_path"] = float(causal.rmsd[t])
        if t > 0:
            rows.append(terms)
        field_prev = field
        s_prev = float(causal.progress_signed[t])
    n = len(rows)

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
        "causal_progress_signed_last": float(causal.progress_signed[-1]),
        "path_rmsd": 0.0 if traj.n_steps == 0 else float(global_align.rmsd.mean()),
        "terminal_score_monitor": (cfg.w_terminal_coverage * global_align.coverage
                                   - cfg.w_terminal_flow * mean("flow_error")
                                   - cfg.w_backtrack * global_align.backtracking_distance),
        "reward_step_sum": float(sum(row["reward_total"] for row in rows)),
        "steps": rows,
        "n_active": int(traj.mask.sum()),
        "config": _config_payload(cfg),
    }


def _config_payload(cfg: RPTeacherConfig) -> dict[str, float | str]:
    return {f.name: getattr(cfg, f.name) for f in fields(cfg)}
