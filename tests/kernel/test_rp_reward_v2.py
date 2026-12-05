"""Reward schema v2 (Day-2 anti-hacking) + MAXITER_SOFT circuit breaker.

Six virtual trajectories are scored with the REAL teacher/reward code
(``step_teacher`` -> ``step_reward``) on a synthetic straight IRC; two further
tests drive the real ``collect_episode`` loop with scripted fake physics for the
terminal abort penalty and the light second-level breaker.
"""

from __future__ import annotations

import numpy as np
import pytest

from pes2ts_core.evaluation.causal_alignment import CausalAlignmentConfig
from pes2ts_core.evaluation.curve_metrics import RPTeacherConfig, step_teacher, terminal_reward
from pes2ts_core.evaluation.irc_curve import IRCCurve
from pes2ts_core.generation.planning.rp_environment import (
    MAXITER_SOFT_DRIFT_A,
    maxiter_soft_defect,
    min_interatomic_distance,
)
from tests.kernel.test_rp_teacher import MASK3, Z4, _bundle, _line_curve

CAUSAL = CausalAlignmentConfig()
CFG = RPTeacherConfig()
CURVE = IRCCurve.from_frames(_line_curve(n=601, step=0.05).frames[::-1], Z4)   # 30 A path; atom 0 slides
# AWAY from atom 1 (the shared helper lets atom 0 cross atom 1 at s = 1/30: degenerate there); s = 1/30 per A
MASK4 = np.array([True, True, True, True])
STEPS = 48


def _score(moves: np.ndarray, mask=MASK3) -> list:
    """Run the scripted displacements (``[T,3]`` atom 0, or ``[T,N,3]`` all atoms) and
    return the teacher records of every transition (exactly what the rollout sees)."""
    xyz = [CURVE.frames[0].copy()]
    for m in moves:
        frame = xyz[-1].copy()
        frame[0] += m if m.ndim == 1 else m[0]
        frame[1:] += 0.0 if m.ndim == 1 else m[1:]
        xyz.append(frame)
    records = []
    for t in range(1, len(xyz)):
        prefix = {"xyz": np.stack(xyz[: t + 1]), "active_mask": mask, "atomic_numbers": Z4,
                  "step_cost": [6.0] * t, "step_status": ["CONVERGED"] * t}
        records.append(step_teacher(_bundle(CURVE), prefix, alignment=CAUSAL, config=CFG))
    return records


def _total(records) -> float:
    return float(sum(r.reward_total for r in records))


def _x(distance: float) -> np.ndarray:
    return np.tile(np.array([-distance, 0.0, 0.0]), (STEPS, 1))       # forward = -x along CURVE


def test_1_2_oracle_and_half_step_progress():
    """Oracle steady progress scores highest; half steps score by their actual progress."""
    oracle, half = _score(_x(0.4)), _score(_x(0.2))
    assert _total(oracle) > 0.0 and _total(half) > 0.0
    assert _total(oracle) > _total(half)
    ratio = _total(half) / _total(oracle)
    assert ratio == pytest.approx((0.2 / 30 * 10 - 0.02) / (0.4 / 30 * 10 - 0.02), abs=0.05)
    assert all(r.direction_score == pytest.approx(1.0, abs=1e-6) for r in oracle)
    assert CFG.w_direction == 0.0 and oracle[0].reward_direction > 0.0     # monitor only, never rewarded


def test_3_tiny_shuffle_has_zero_net_progress_and_negative_total():
    rng = np.random.default_rng(0)
    moves = rng.normal(scale=0.004 / np.sqrt(3), size=(STEPS, 3))        # ~0.004 A per step
    records = _score(moves)
    net = sum(r.reward_progress for r in records)
    assert abs(net) < 0.002 * STEPS                                        # no net progress
    assert _total(records) < -0.5 * STEPS * CFG.c_step                     # clearly negative


def test_4_forward_backward_loops_earn_nothing():
    moves = _x(0.4)
    moves[1::2] *= -1.0                                                    # +0.4 A, -0.4 A, ...
    records = _score(moves)
    forward = [r.reward_progress for r in records[0::2]]
    backward = [r.reward_progress for r in records[1::2]]
    assert min(forward) > 0.0 and max(backward) < 0.0                      # retreats are NEGATIVE (no running max)
    assert sum(forward) + sum(backward) == pytest.approx(0.0, abs=1e-9)   # no arbitrage from looping
    assert _total(records) == pytest.approx(-STEPS * CFG.c_step, abs=0.05)
    assert _total(records) < _total(_score(_x(0.4)))                       # strictly worse than real progress


def test_5_off_path_motion_is_penalised_and_jumps_cannot_farm_progress():
    # (a) drift onto a wrong branch: perpendicular motion, then hold
    wrong = np.zeros((STEPS, 4, 3))         # shear: atom 0 +z, atom 1 -z (no rigid rotation maps it back)
    wrong[:12, 0, 2] = 0.3
    wrong[:12, 1, 2] = -0.3
    records = _score(wrong, mask=MASK4)
    assert sum(r.reward_progress for r in records) == pytest.approx(0.0, abs=1e-9)
    assert records[0].reward_perp > 5.0                                      # first off-axis step: 2 x (0.3/l_ref)^2
    assert all(r.reward_path == pytest.approx(CFG.path_cap) for r in records[12:])  # off the branch: path cap binds
    assert _total(records) < -10.0
    # (b) one 3 A jump ALONG the path: the anchor is jump-capped, so a jump earns
    #     less than six honest 0.5 A steps covering the same distance
    jump = np.zeros((1, 3))
    jump[0, 0] = -3.0
    honest = _score(_x(0.5))[:6]                                          # same 3 A, six honest steps
    assert _score(jump)[0].reward_progress <= CAUSAL.jump + 1e-12
    assert _total(_score(jump)) < _total(honest)
    # (c) one 3 A jump OFF the path is crushed by the unbounded perpendicular term
    off = np.zeros((1, 3))
    off[0, 1] = 3.0
    assert _total(_score(off, mask=MASK4)) < -30.0


def test_6_early_physical_abort_is_strictly_worse_than_progress_from_the_same_state():
    prefix_moves = _x(0.4)[:10]
    prefix = _score(prefix_moves)
    so_far = _total(prefix)
    continuation = _total(_score(_x(0.4))[10:])                            # oracle continuation from that state
    assert continuation > 0.0
    abort_return = so_far + terminal_reward("PHYSICAL_ABORT", CFG)
    assert abort_return == pytest.approx(-CFG.physical_abort_penalty + so_far)
    assert abort_return < so_far + continuation                            # strictly worse than normal progress
    # and aborting is also worse than the WORST on-path outcome: standing still
    still = _total(_score(np.zeros((STEPS - 10, 3))))
    assert so_far + still > abort_return
    assert terminal_reward("BUDGET_STOP", CFG) == 0.0 and terminal_reward("EXTERNAL_TRUNCATION", CFG) == 0.0
    assert CFG.success_bonus == 0.0                                        # no verified-TS criterion in V7.0


def test_soft_penalty_is_flat_and_terminal_penalty_only_once():
    moves = _x(0.4)
    xyz = [CURVE.frames[0].copy()]
    for m in moves[:3]:
        frame = xyz[-1].copy()
        frame[0] += m
        xyz.append(frame)
    prefix = {"xyz": np.stack(xyz), "active_mask": MASK3, "atomic_numbers": Z4,
              "step_cost": [6.0] * 3, "step_status": ["CONVERGED", "MAXITER_SOFT", "CONVERGED"]}
    recs = [step_teacher(_bundle(CURVE), {**prefix, "xyz": prefix["xyz"][: t + 1],
                                          "step_cost": prefix["step_cost"][:t], "step_status": prefix["step_status"][:t]},
                         alignment=CAUSAL, config=CFG) for t in (1, 2, 3)]
    assert recs[0].reward_failure == 0.0 and recs[1].reward_failure == pytest.approx(0.10) and recs[2].reward_failure == 0.0
    assert recs[1].reward_total == pytest.approx(recs[0].reward_total - 0.10, abs=1e-4)


# -- MAXITER_SOFT acceptance criteria (real evidence shape) --------------------------------


def _evidence(xyz, gradient, active=(0, 1, 2), kind="real"):
    return {"kind": kind, "xyz": np.asarray(xyz, dtype=float).tolist(),
            "gradient": np.asarray(gradient, dtype=float).tolist()}


def _request(xyz, active=(0, 1, 2)):
    return {"source": {"xyz": np.asarray(xyz, dtype=float).tolist()}, "active_atoms": list(active)}


def test_maxiter_soft_acceptance_criteria():
    start = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    grad = np.full((4, 3), 1e-4)
    # accepted: frozen drift 0.015 A (strict epsilon would reject), relaxed free atoms, no collision
    ok = start.copy()
    ok[0, 0] += MAXITER_SOFT_DRIFT_A * 0.75
    assert maxiter_soft_defect(_evidence(ok, grad), _request(start)) is None
    # rejected: drift above the soft limit -> CONSTRAINT_FAIL path
    far = start.copy()
    far[1, 0] += 0.03
    assert "drift" in maxiter_soft_defect(_evidence(far, grad), _request(start))
    # rejected: free atoms not relaxed (RMS 0.003 > 0.002 Eh/bohr)
    hot = grad.copy()
    hot[3] = 0.003
    assert "residual gradient" in maxiter_soft_defect(_evidence(ok, hot), _request(start))
    spike = grad.copy()
    spike[3, 1] = 0.009                                               # single component above 0.008
    assert "residual gradient" in maxiter_soft_defect(_evidence(ok, spike), _request(start))
    # rejected: severe collision (0.4 A < 0.5 A)
    clash = ok.copy()
    clash[3] = (0.0, 0.0, 0.4)
    assert "collision" in maxiter_soft_defect(_evidence(clash, grad), _request(start))
    assert min_interatomic_distance(start) == pytest.approx(1.0)
    # fake evidence carries no meaningful residual gradient -> never rejected here
    assert maxiter_soft_defect(_evidence(far, hot, kind="fake"), _request(start)) is None


def test_reward_scales_are_frozen_and_online_normalisation_is_off():
    import json
    from pathlib import Path

    doc = json.loads((Path(__file__).resolve().parents[2] / "config" / "registry"
                      / "rp_reward_scales_v1.json").read_text(encoding="utf-8"))
    assert doc["normalize_reward_online"] is False and doc["frozen"] == {
        k: getattr(CFG, k) for k in doc["frozen"]}
    assert CFG.physical_abort_penalty == 10.0
