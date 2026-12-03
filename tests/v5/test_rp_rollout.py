"""collect_episode with the fake backend: full episode, shield rejection, frozen policy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pes2ts_core.contracts.rp_actions import SHIELD_OK, SHIELD_REJECT_OVER_CAP, ShieldDecision
from pes2ts_core.contracts.rp_relax import validate_relax_request
from pes2ts_core.generation.planning.rp_environment import kabsch_align
from pes2ts_v5.data.rp_rollout import RPRolloutError, collect_episode, minimal_legality_check
from tests.v5.rp_testkit import (
    ACTIVE,
    intent,
    make_backend,
    make_config,
    make_model,
    make_state,
    make_teacher,
)

MASK = np.array(ACTIVE)


def test_full_episode_against_fake_backend_records_everything():
    cfg = make_config(max_steps=4)
    model = make_model(cfg)
    backend = make_backend()
    teacher = make_teacher()
    ep = collect_episode(model, make_state(energy=-1.0), backend, config=cfg, intent=intent(), teacher=teacher,
                         seed=3)
    assert ep.length == 4 and backend.calls == 4 and ep.record.termination_reason == "BUDGET_STOP"
    assert ep.policy_version == model.policy_version and ep.role == "ppo"
    for t in ep.transitions:
        assert validate_relax_request(backend.submitted[0]) == []
        assert t.step_status == "CONVERGED" and not t.shield_intervened
        assert t.policy_version == model.policy_version and t.cpu_seconds is not None
        assert t.cost_source == "fake" and t.n_energy_eval == 9 and t.n_attempts == 1
        assert np.all(t.xyz_relaxed_raw[MASK] == (t.xyz_before + t.action_executed)[MASK])  # frozen core (raw)
        assert np.all(t.action_sampled[~MASK] == 0) and np.all(t.action_mean_old[~MASK] == 0)
        assert t.reward_total is not None and t.teacher_record_ref is not None
        assert t.energy_relative is not None
    last = ep.transitions[-1]
    assert last.terminated and not last.truncated
    assert ep.transitions[1].parent_record_sha256 == ep.transitions[0].record_sha256()
    assert ep.record.total_energy_calls == 4 * 9 and ep.record.cost_complete
    assert len(ep.actor_views) == len(ep.critic_views) == len(ep.values) == 4


def test_scripted_statuses_map_to_contract_control_actions():
    cfg = make_config(max_steps=3)
    model = make_model(cfg)
    b = make_backend(script=["SCF_FAIL", "CONVERGED", "TIMEOUT"])
    ep = collect_episode(model, make_state(), b, config=cfg, intent=intent(), seed=1)
    first = ep.transitions[0]
    assert first.step_status == "CONVERGED" and first.n_attempts == 2 and first.retry_count == 1
    assert b.calls == 3 and ep.transitions[-1].step_status == "TIMEOUT"
    assert ep.record.termination_reason == "EXTERNAL_TRUNCATION" and ep.record.censored_reason == "censored_timeout"
    assert ep.transitions[-1].truncated and not ep.transitions[-1].terminated
    b2 = make_backend(script=["CONSTRAINT_FAIL"])
    ep2 = collect_episode(model, make_state(), b2, config=cfg, intent=intent())
    assert ep2.length == 1 and ep2.record.termination_reason == "PHYSICAL_ABORT" and ep2.transitions[0].terminated
    b3 = make_backend(script=["SCF_FAIL", "SCF_FAIL"])
    ep3 = collect_episode(model, make_state(), b3, config=cfg, intent=intent())
    assert ep3.transitions[0].step_status == "SCF_FAIL" and ep3.transitions[0].retry_count == 1
    assert ep3.transitions[0].n_attempts == 2 and b3.calls == 2
    assert ep3.length == 1 and ep3.record.termination_reason == "PHYSICAL_ABORT"   # contract §5.1 (A's env)
    b4 = make_backend(script=["PARSER_FAIL"])
    ep4 = collect_episode(model, make_state(), b4, config=cfg, intent=intent())
    assert ep4.record.termination_reason == "EXTERNAL_TRUNCATION"
    assert ep4.record.censored_reason == "censored_host_circuit_breaker" and ep4.transitions[0].truncated


def test_rejected_action_never_reaches_the_backend():
    cfg = make_config(max_steps=2)
    model = make_model(cfg)
    backend = make_backend()

    class OverCap:
        def __call__(self, state, action):
            return ShieldDecision(False, SHIELD_REJECT_OVER_CAP, None, "test")

    ep = collect_episode(model, make_state(), backend, config=cfg, intent=intent(), shield=OverCap())
    assert backend.calls == 0 and ep.length == 2
    for t in ep.transitions:
        assert t.shield_intervened and t.shield_code == SHIELD_REJECT_OVER_CAP
        assert t.action_executed is None and t.step_status == "ACTION_ILLEGAL"
        assert t.request_ref is None and t.cpu_seconds == 0.0 and t.cost_source == "unattempted"
        assert t.old_log_prob is not None                          # raw probability is kept
        assert np.all(t.xyz_proposed == t.xyz_before + t.action_sampled)   # env keeps the rejected proposal


def test_minimal_legality_check_cases():
    state = make_state()
    ok = minimal_legality_check(state, np.zeros((4, 3)))
    assert ok.legal and ok.shield_code == SHIELD_OK
    bad = np.zeros((4, 3))
    bad[0, 0] = 0.21
    assert minimal_legality_check(state, bad).shield_code == SHIELD_REJECT_OVER_CAP
    bad[0, 0] = 0.0
    bad[3, 0] = 1e-9
    assert minimal_legality_check(state, bad).shield_code == "REJECT_OFF_CORE"
    assert minimal_legality_check(state, np.full((4, 3), np.nan)).shield_code == "REJECT_NONFINITE"


def test_policy_is_frozen_during_the_episode():
    cfg = make_config(max_steps=1)
    model = make_model(cfg)
    ep_version_before = model.policy_version

    class Mutating:
        def __init__(self):
            self.calls = 0

        def __call__(self, prefix, state):
            self.calls += 1
            with torch.no_grad():
                model.actor.head.bias.add_(1e-3)
            return None

    with pytest.raises(RPRolloutError, match="POLICY_CHANGED_DURING_EPISODE"):
        collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent(), teacher=Mutating())
    assert model.policy_version != ep_version_before


def test_kabsch_alignment_recovers_a_rigid_motion():
    rng = np.random.default_rng(0)
    mobile = rng.normal(size=(5, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    moved = mobile @ q.T + np.array([1.0, -2.0, 0.5])
    aligned, rot = kabsch_align(moved, mobile, weights=np.ones(5))
    assert np.allclose(aligned, mobile, atol=1e-8) and np.allclose(rot @ rot.T, np.eye(3), atol=1e-8) and np.linalg.det(rot) == pytest.approx(1.0)

