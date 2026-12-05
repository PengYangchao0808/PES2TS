"""Reward schema v2 in the REAL rollout loop (fake backend): terminal abort penalty
and the light second-level MAXITER_SOFT breaker.  Pure-numpy reward tests live in
``tests/kernel/test_rp_reward_v2.py``."""

from __future__ import annotations

import dataclasses

import pytest

from pes2ts_core.contracts.rp_actions import RPBudget
from pes2ts_v5.data.rp_rollout import collect_episode
from tests.v5.rp_testkit import intent, make_backend, make_config, make_model, make_state, make_teacher


def _episode(script, max_steps=10):
    cfg = make_config(max_steps=max_steps, batch=1, iterations=1, max_kl=1e9)
    model = make_model(cfg)
    state = dataclasses.replace(make_state(), budget_remaining=RPBudget(16, 4096, 400.0, 800.0))
    return collect_episode(model, state, make_backend(script=script), config=cfg, intent=intent(),
                           teacher=make_teacher(), role="ppo")


def test_terminal_abort_penalty_is_added_once_in_the_real_loop():
    ep = _episode(["CONVERGED", "CONVERGED", "CONSTRAINT_FAIL", "CONVERGED"], max_steps=6)
    assert ep.length == 3 and ep.record.termination_reason == "PHYSICAL_ABORT"
    assert ep.transitions[-1].terminated and ep.transitions[-1].step_status == "CONSTRAINT_FAIL"
    last, teacher = ep.transitions[-1], ep.teacher_records[-1]
    assert last.reward_total == pytest.approx(teacher.reward_total - 10.0, abs=1e-6)
    assert all(abs(t.reward_total) < 1.0 for t in ep.transitions[:-1])          # no penalty on earlier steps
    assert ep.record.candidate_frames["maxiter_soft_steps"] == 0


def test_two_consecutive_soft_steps_abort_the_episode():
    ep = _episode(["CONVERGED", "MAXITER_SOFT", "MAXITER_SOFT", "CONVERGED", "CONVERGED"], max_steps=6)
    assert ep.length == 3 and ep.record.termination_reason == "PHYSICAL_ABORT"
    assert [t.step_status for t in ep.transitions] == ["CONVERGED", "MAXITER_SOFT", "MAXITER_SOFT"]
    assert ep.record.candidate_frames["maxiter_soft_steps"] == 2
    soft, first = ep.teacher_records[2], ep.teacher_records[1]      # frame t evaluates the step t-1
    cfg = ep.reward_spec_sha256 and make_config(max_steps=6).reward
    assert soft.reward_failure == pytest.approx(0.10)                                     # flat -0.10 soft penalty
    assert soft.reward_total == pytest.approx(
        cfg.progress_weight * soft.reward_progress - cfg.perp_weight * soft.reward_perp
        - cfg.path_weight * soft.reward_path - 0.10 - cfg.step_cost, abs=1e-5)
    assert first.reward_failure == 0.0
    assert ep.transitions[-1].reward_total < ep.teacher_records[-1].reward_total  # terminal penalty applied


def test_five_soft_steps_in_total_abort_even_when_not_consecutive():
    script = ["MAXITER_SOFT", "CONVERGED"] * 4 + ["MAXITER_SOFT", "CONVERGED", "CONVERGED"]
    ep = _episode(script, max_steps=10)
    assert ep.length == 9 and ep.record.termination_reason == "PHYSICAL_ABORT"
    assert ep.record.candidate_frames["maxiter_soft_steps"] == 5


def test_isolated_soft_steps_do_not_abort():
    ep = _episode(["MAXITER_SOFT", "CONVERGED", "CONVERGED", "MAXITER_SOFT", "CONVERGED"], max_steps=5)
    assert ep.record.termination_reason == "BUDGET_STOP" and ep.length == 5
    assert ep.record.candidate_frames["maxiter_soft_steps"] == 2
    assert all(t.reward_total is not None and t.reward_total > -10.0 for t in ep.transitions)
