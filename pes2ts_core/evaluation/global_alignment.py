"""Global monotonic DP alignment of a *finished* episode onto the IRC (V7.0 §3.3).

This module is only called after the episode ends (final scoring, benchmark);
its output must never enter a step reward or the Critic.  The curve is
re-sampled on ``n_points`` equidistant arc-length nodes; ``cost[t, k]`` is the
squared Kabsch RMSD of the active atoms between trajectory frame ``t`` and node
``k``.  A classic O(T·M) dynamic programme returns the **monotone**
(node index non-decreasing) path of minimum total cost, and the per-step
``global_aligned_progress`` is the node index divided by ``M - 1``.

Backtracking is measured on the *free* nearest anchors (unconstrained
projection of every frame): it is the total decrease of the free anchor level
along the episode, in arc-length units, and is ``0`` for a monotone path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from pes2ts_core.evaluation.causal_alignment import TrajectoryView, as_trajectory
from pes2ts_core.evaluation.irc_curve import IRCCurve, rigid_transform

__all__ = [
    "GLOBAL_ALIGNMENT_VERSION",
    "GlobalAlignment",
    "GlobalAlignmentConfig",
    "GlobalAlignmentError",
    "align_trajectory",
]

GLOBAL_ALIGNMENT_VERSION: Final[str] = "global_monotone_dp_v1"


class GlobalAlignmentError(ValueError):
    """Typed rejection for malformed trajectories / configurations."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class GlobalAlignmentConfig:
    n_points: int = 101       # arc-length nodes of the DP grid
    n_refine: int = 12        # golden-section refine of the free anchors
    version: str = GLOBAL_ALIGNMENT_VERSION

    def __post_init__(self) -> None:
        if self.n_points < 2 or self.n_refine < 0:
            raise GlobalAlignmentError("CONFIG_INVALID", "n_points >= 2 and n_refine >= 0 required")


@dataclass(frozen=True, slots=True)
class GlobalAlignment:
    """Result of the global alignment of one full trajectory."""

    progress: np.ndarray        # (T,) monotone DP progress in [0, 1]
    free_anchor: np.ndarray     # (T,) unconstrained nearest-anchor level
    rmsd: np.ndarray            # (T,) aligned RMSD (Å) along the DP path
    coverage: float             # max of ``free_anchor`` (furthest point reached)
    final_progress: float       # ``progress[-1]``
    backtracking_distance: float  # total free-anchor retreat (arc-length units)
    path_cost: float            # sum of squared RMSD along the DP path
    config: GlobalAlignmentConfig
    version: str = GLOBAL_ALIGNMENT_VERSION


def _node_costs(curve: IRCCurve, xyz: np.ndarray, mask: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Squared aligned RMSD of frame ``xyz`` against every node (active atoms)."""
    rot_by_node = [rigid_transform(node, xyz, mask) for node in nodes]
    out = np.empty(len(nodes))
    w_sum = float(mask.sum())
    for k, (rot, t) in enumerate(rot_by_node):
        fitted = (rot @ nodes[k].T).T + t
        residual = ((fitted - xyz) ** 2).sum(axis=1)
        out[k] = float((mask * residual).sum() / w_sum)
    return out


def _monotone_path(cost: np.ndarray) -> list[int]:
    """Arg-min monotone (non-decreasing, arbitrary skips) path through ``cost`` ``[T, M]``.

    ``best_t[k] = cost[t, k] + min_{j <= k} best_{t-1}[j]``; the running
    minimum/argmin over ``j`` keeps it O(T·M).
    """
    n_steps, n_nodes = cost.shape
    best = cost[0].copy()
    back = np.zeros((n_steps, n_nodes), dtype=np.int64)
    idx = np.arange(n_nodes)
    for t in range(1, n_steps):
        running = np.minimum.accumulate(best)
        # forward-fill the index of the last new running minimum
        argmin = np.maximum.accumulate(np.where(best <= running, idx, -1))
        back[t] = argmin
        best = cost[t] + running
    path = [int(np.argmin(best))]
    for t in range(n_steps - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    path.reverse()
    return path


def align_trajectory(curve: IRCCurve, trajectory: object,
                     config: GlobalAlignmentConfig | None = None) -> GlobalAlignment:
    """Monotonic DP alignment of a complete trajectory (episode already ended)."""
    cfg = config or GlobalAlignmentConfig()
    traj: TrajectoryView = as_trajectory(trajectory)
    if traj.n_atoms != curve.n_atoms:
        raise GlobalAlignmentError("ATOM_COUNT_MISMATCH",
                                   f"trajectory N={traj.n_atoms} != curve N={curve.n_atoms}")
    nodes = np.stack([curve.interpolate(u) for u in np.linspace(0.0, 1.0, cfg.n_points)])
    mask = traj.mask.astype(np.float64)
    cost = np.stack([_node_costs(curve, traj.xyz[t], mask, nodes) for t in range(traj.n_steps)])
    path = _monotone_path(cost)
    progress = np.asarray(path, dtype=np.float64) / (cfg.n_points - 1)
    free = np.empty(traj.n_steps)
    for t in range(traj.n_steps):
        free[t] = curve.project(traj.xyz[t], traj.mask, n_grid=max(cfg.n_points, 21),
                                n_refine=cfg.n_refine)[0]
    retreats = np.maximum(0.0, -np.diff(free)) if traj.n_steps > 1 else np.zeros(0)
    return GlobalAlignment(
        progress=progress,
        free_anchor=free,
        rmsd=np.sqrt(np.maximum(cost[np.arange(traj.n_steps), path], 0.0)),
        # coverage = furthest free anchor reached (a retreat is charged through
        # D_backtrack; the monotone path is reported separately)
        coverage=float(free.max()),
        final_progress=float(progress[-1]),
        backtracking_distance=float(retreats.sum()),
        path_cost=float(cost[np.arange(traj.n_steps), path].sum()),
        config=cfg,
    )
