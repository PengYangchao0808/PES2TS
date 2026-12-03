"""Deterministic candidate buffer: rules, CANDIDATE_SUBMIT, STAGNATION_STOP, fallback."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from pes2ts_core.contracts.rp_records import CANDIDATE_RULES, RPTransitionRecordV1
from pes2ts_core.generation.planning import rp_candidates
from pes2ts_core.generation.planning.rp_candidates import RPCandidateBuffer, RPCandidateConfig

MASK = (True, True, True, False)


def _frame(step: int, energy: float | None, *, grad: float | None = 0.001, motion: float = 0.2,
           q: float | None = None, status: str = "CONVERGED") -> RPTransitionRecordV1:
    gradient = None if grad is None else np.full((4, 3), grad / np.sqrt(12.0))
    delta = np.zeros((4, 3))
    delta[np.asarray(MASK)] = motion
    return RPTransitionRecordV1(
        reaction_id="RXN", episode_id="RXN:ep", step_id=step, policy_version="p", physics_version="fake_harmonic_v1",
        parent_record_sha256=None, atomic_numbers=(1, 6, 1, 8), active_mask=MASK,
        xyz_before=np.zeros((4, 3)), action_sampled=np.zeros((4, 3)), action_executed=np.zeros((4, 3)),
        xyz_proposed=np.zeros((4, 3)), xyz_relaxed_raw=np.zeros((4, 3)), xyz_relaxed_aligned=None,
        delta_xyz_effective=delta, action_mean_old=np.zeros((4, 3)), action_std_old=np.ones((4, 3)),
        old_log_prob=0.0, shield_intervened=False, shield_code="OK", step_status=status, orca_status=status,
        request_ref=None, evidence_ref=None, energy_absolute=energy, energy_relative=energy,
        gradient_raw=gradient, process_pred=None if q is None else {"q_ts": q}, cpu_seconds=0.1, wall_seconds=0.1)


def _walk(buffer: RPCandidateBuffer, frames):
    events = []
    for frame in frames:
        events.append(buffer.observe(frame))
    return events


def test_rules_are_recorded_and_subset_of_frozen_vocabulary() -> None:
    buf = RPCandidateBuffer(RPCandidateConfig(min_steps=0, consecutive=10))
    _walk(buf, [_frame(0, -5.0, grad=0.5, motion=0.5), _frame(1, -4.9, grad=0.5, motion=0.5),
                _frame(2, -4.95, grad=0.5, motion=0.5)])
    assert buf.candidate_frames == {"highest_energy": 0}  # first hit per rule
    assert set(buf.candidate_frames) <= set(CANDIDATE_RULES)


def test_best_process_requires_q_gradient_and_local_max_together() -> None:
    cfg = RPCandidateConfig(min_steps=0, consecutive=10)
    q_only = RPCandidateBuffer(cfg)
    _walk(q_only, [_frame(0, -5.0, grad=0.5, q=0.99), _frame(1, -4.9, grad=0.5, q=0.99),
                   _frame(2, -4.8, grad=0.5, q=0.99)])
    assert "best_process" not in q_only.candidate_frames
    peak = RPCandidateBuffer(cfg)
    _walk(peak, [_frame(0, -5.0, grad=0.001, q=0.2, motion=0.5), _frame(1, -4.9, grad=0.001, q=0.9, motion=0.5),
                 _frame(2, -4.95, grad=0.001, q=0.95, motion=0.5)])
    assert peak.candidate_frames.get("best_process") == 1  # local max + low grad + q>=0.6
    assert peak.candidate_frames["low_gradient_near_peak"] == 0  # first frame is a trivial running max
    low = RPCandidateBuffer(cfg)
    _walk(low, [_frame(0, -5.0, grad=0.001, motion=0.5), _frame(1, -4.99, grad=0.001, motion=0.5),
                _frame(2, -4.995, grad=0.05, motion=0.5)])
    assert low.candidate_frames["low_gradient_near_peak"] == 0
    assert low.candidate_frames["highest_energy"] == 0  # first hit per rule (frame 0 is the trivial max)
    assert "best_process" not in low.candidate_frames  # no q at all


def test_candidate_submit_needs_consecutive_hits_and_min_steps_guard() -> None:
    cfg = RPCandidateConfig(min_steps=4, consecutive=3)
    rising = [_frame(i, -5.0 + 0.1 * i, motion=0.5) for i in range(6)]  # highest_energy every step
    buf = RPCandidateBuffer(cfg)
    events = _walk(buf, rising)
    assert [e.candidate_submit for e in events] == [False, False, False, False, True, True]  # fires once at the guard
    assert events[-1].submitted_step_id == 4 and buf.termination_reason == "CANDIDATE_SUBMIT"
    assert buf.summary()["candidate_frames"]["highest_energy"] == 0
    broken = [_frame(0, -5.0, motion=0.5), _frame(1, -4.9, motion=0.5), _frame(2, -4.95, motion=0.5),
              _frame(3, -4.8, motion=0.5), _frame(4, -4.7, motion=0.5)]
    buf2 = RPCandidateBuffer(cfg)
    assert not any(e.candidate_submit for e in _walk(buf2, broken))  # streak reset at step 2 -> only 2 hits
    buf3 = RPCandidateBuffer(RPCandidateConfig(min_steps=10, consecutive=2))
    assert not any(e.candidate_submit for e in _walk(buf3, rising))  # guard not reached


def test_process_q_alone_can_never_stop_the_episode() -> None:
    cfg = RPCandidateConfig(min_steps=0, consecutive=2, stagnation_steps=2)
    buf = RPCandidateBuffer(cfg)
    frames = [_frame(i, -5.0 - 0.05 * i, grad=0.3, q=0.99, motion=0.5) for i in range(12)]
    events = _walk(buf, frames)
    assert not any(e.candidate_submit or e.stagnation for e in events)
    assert buf.termination_reason is None and "best_process" not in buf.candidate_frames


def test_stagnation_uses_effective_reaction_coordinate_change() -> None:
    cfg = RPCandidateConfig(min_steps=2, consecutive=10, stagnation_steps=3, stagnation_tol_a=0.02)
    buf = RPCandidateBuffer(cfg)
    frames = [_frame(0, -5.0, motion=0.3), _frame(1, -4.9, motion=0.01), _frame(2, -4.9, motion=0.01),
              _frame(3, -4.9, motion=0.005)]
    events = _walk(buf, frames)
    assert [e.stagnation for e in events] == [False, False, False, True]
    assert buf.termination_reason == "STAGNATION_STOP"
    reset = RPCandidateBuffer(cfg)
    _walk(reset, [_frame(0, -5.0, motion=0.01), _frame(1, -4.9, motion=0.01), _frame(2, -4.9, motion=0.5),
                  _frame(3, -4.9, motion=0.01), _frame(4, -4.9, motion=0.01)])
    assert reset.termination_reason is None  # the big step reset the run


def test_rejected_and_soft_frames_and_determinism() -> None:
    buf = RPCandidateBuffer(RPCandidateConfig(min_steps=0, consecutive=2, stagnation_steps=2))
    illegal = _frame(0, None, status="ACTION_ILLEGAL")
    assert buf.observe(illegal).rules_hit == () and not buf.frames
    assert "import random" not in inspect.getsource(rp_candidates)  # no randomness anywhere
    frames = [_frame(i, -5.0 + 0.01 * (i % 2), motion=0.3) for i in range(8)]
    a, b = RPCandidateBuffer(), RPCandidateBuffer()
    _walk(a, frames)
    _walk(b, frames)
    assert a.summary() == b.summary()


def test_fallback_rule_is_deterministic() -> None:
    empty = RPCandidateBuffer()
    assert empty.fallback() is None
    buf = RPCandidateBuffer(RPCandidateConfig(min_steps=99, consecutive=99))
    _walk(buf, [_frame(0, -5.0, grad=0.5, motion=0.5), _frame(1, -4.0, grad=0.5, motion=0.5),
                _frame(2, -4.0, grad=0.001, motion=0.5), _frame(3, -4.2, grad=0.001, motion=0.5,
                                                                status="MAXITER_SOFT")])
    chosen = buf.fallback()
    assert chosen is not None and chosen.step_id == 2  # low-gradient pool, highest energy, earliest on ties
    assert buf.summary()["termination_reason"] is None
    with pytest.raises(ValueError):
        RPCandidateConfig(consecutive=0)
