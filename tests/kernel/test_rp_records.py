"""L3 tests: RP record round-trip, SHA chaining, termination/cost semantics."""

from __future__ import annotations

import numpy as np
import pytest

from pes2ts_core.contracts.rp_records import (
    RPEpisodeRecordV1,
    RPRecordError,
    RPTeacherRecordV1,
    RPTransitionRecordV1,
    RPValidationCostV1,
)
from tests.kernel.rp_fixtures import (
    MINIMAL_ACTIVE_MASK,
    MINIMAL_ATOMIC_NUMBERS,
    MINIMAL_TARGET_XYZ,
    MINIMAL_XYZ,
)


def _transition(**overrides):
    base = dict(
        reaction_id="RXN_TEST_0001", episode_id="RXN_TEST_0001:ep0", step_id=0,
        policy_version="p0", physics_version="fake_harmonic_v1", parent_record_sha256=None,
        atomic_numbers=MINIMAL_ATOMIC_NUMBERS, active_mask=MINIMAL_ACTIVE_MASK,
        xyz_before=MINIMAL_XYZ.copy(), action_sampled=np.zeros((4, 3)),
        action_executed=np.zeros((4, 3)), xyz_proposed=MINIMAL_XYZ.copy(),
        xyz_relaxed_raw=MINIMAL_TARGET_XYZ.copy(), xyz_relaxed_aligned=MINIMAL_TARGET_XYZ.copy(),
        delta_xyz_effective=MINIMAL_TARGET_XYZ - MINIMAL_XYZ,
        action_mean_old=np.zeros((4, 3)), action_std_old=np.full((4, 3), 0.01),
        old_log_prob=-3.0, shield_intervened=False, shield_code="OK", step_status="CONVERGED",
        orca_status="CONVERGED", request_ref="r" * 64, evidence_ref="e" * 64,
        n_energy_eval=9, n_gradient_eval=9, n_orca_iterations=8, cpu_seconds=0.01,
        wall_seconds=0.01,
    )
    base.update(overrides)
    return RPTransitionRecordV1(**base)


def test_transition_round_trip_and_sha_stability():
    rec = _transition()
    payload = rec.to_payload()
    assert payload["schema_version"] == "pes2ts_rp_transition_v1"
    assert rec.record_sha256() == _transition().record_sha256()
    assert rec.record_sha256() != _transition(step_id=1).record_sha256()
    # parent chaining
    child = _transition(step_id=1, parent_record_sha256=rec.record_sha256())
    assert child.parent_record_sha256 == rec.record_sha256()
    # arrays are serialized at float32 archive precision
    assert payload["xyz_before"][0][0] == pytest.approx(float(np.float32(MINIMAL_XYZ[0, 0])))


def test_physics_detail_is_additive_in_the_payload():
    """Day-2: the typed failure detail is written only when present (older records stay valid)."""
    plain = _transition()
    assert "physics_detail" not in plain.to_payload()
    detail = "free-atom residual gradient rms 0.012 / max 0.042 Eh/bohr above the soft limits"
    failed = _transition(step_status="GEOMETRY_FAIL", orca_status="MAXITER_SOFT", physics_detail=detail)
    assert failed.to_payload()["physics_detail"] == detail
    assert failed.record_sha256() != plain.record_sha256()


def test_transition_rejects_missing_cost_without_reason_and_bad_semantics():
    with pytest.raises(RPRecordError, match="COST_MISSING"):
        _transition(cpu_seconds=None, wall_seconds=None)
    ok = _transition(cpu_seconds=None, wall_seconds=None, step_status="TIMEOUT",
                     cost_missing_reason="wall budget exceeded")
    assert ok.cpu_seconds is None
    with pytest.raises(RPRecordError, match="TERM_TRUNCATED_BOTH"):
        _transition(terminated=True, truncated=True)
    with pytest.raises(RPRecordError, match="CENSORED_REASON_UNKNOWN"):
        _transition(truncated=True, censored_reason="done")
    with pytest.raises(RPRecordError, match="LOGPROB_NONFINITE"):
        _transition(old_log_prob=float("nan"))
    # rejected step keeps the raw probability, has no executed action / frame
    rej = _transition(action_executed=None, shield_intervened=True,
                      shield_code="REJECT_OVER_CAP", step_status="ACTION_ILLEGAL",
                      xyz_relaxed_raw=None, xyz_relaxed_aligned=None, delta_xyz_effective=None,
                      request_ref=None, evidence_ref=None, n_energy_eval=0, n_gradient_eval=0)
    assert rej.action_sampled is not None and rej.old_log_prob == -3.0


def test_teacher_record_requires_consistent_shapes():
    with pytest.raises(RPRecordError, match="SHAPE"):
        RPTeacherRecordV1(
            reference_irc_id="IRC_TEST_0001", reference_arc_length=2.0, causal_progress=0.1,
            causal_progress_signed=0.1, global_aligned_progress=None,
            target_displacement=np.zeros((4, 3)), target_active_action=np.zeros((3, 3)),
            direction_score=1.0, flow_error=0.0, spectator_error=0.0, reward_direction=1.0,
            reward_progress=0.0, reward_cost=-0.01, reward_failure=0.0, reward_total=0.99,
            terminal_reward=None, teacher_version="t0", alignment_version="a0",
            reference_access_log_ref="log:1",
        )
    t = RPTeacherRecordV1(
        reference_irc_id="IRC_TEST_0001", reference_arc_length=2.0, causal_progress=0.1,
        causal_progress_signed=-0.05, global_aligned_progress=None,
        target_displacement=np.zeros((4, 3)), target_active_action=np.zeros((4, 3)),
        direction_score=1.0, flow_error=0.0, spectator_error=0.0, reward_direction=1.0,
        reward_progress=0.0, reward_cost=-0.01, reward_failure=0.0, reward_total=0.99,
        terminal_reward=None, teacher_version="t0", alignment_version="a0",
        reference_access_log_ref="log:1",
    )
    assert t.global_aligned_progress is None  # prefix scoring never sees the global anchor
    assert t.record_sha256() == t.record_sha256()


def _episode(**overrides):
    base = dict(
        reaction_id="RXN_TEST_0001", cohort_id="v7_rl_pilot_5k_v1", role="interaction_train",
        episode_id="RXN_TEST_0001:ep0", seed=17, policy_version="p0",
        physics_version="fake_harmonic_v1", reward_spec_sha256="s" * 64,
        termination_reason="BUDGET_STOP", total_steps=48, total_energy_calls=100,
        total_gradient_calls=100, total_cpu_seconds=1.0, total_wall_seconds=2.0,
    )
    base.update(overrides)
    return RPEpisodeRecordV1(**base)


def test_episode_unattempted_is_not_failed_and_censoring_is_explicit():
    ep = _episode()
    assert ep.optts_result == "unattempted" and ep.verified_target_ts is None
    with pytest.raises(RPRecordError, match="VERIFIED_WITHOUT_ATTEMPT"):
        _episode(verified_target_ts=False)
    with pytest.raises(RPRecordError, match="REFINEMENT_STATE_UNKNOWN"):
        _episode(irc_result="maybe")
    with pytest.raises(RPRecordError, match="CANDIDATE_RULE_UNKNOWN"):
        _episode(selected_candidate_rule="q_high")
    censored = _episode(termination_reason="EXTERNAL_TRUNCATION", total_cpu_seconds=None,
                        total_wall_seconds=None, cost_complete=False,
                        censored_reason="censored_host_circuit_breaker")
    assert censored.to_payload()["cost_complete"] is False


def test_validation_cost_zero_success_denominator_is_safe():
    cost = RPValidationCostV1(
        reaction_id="RXN_TEST_0001", N_energy=50, N_gradient=50, N_Hessian=0, N_OptTS_trials=0,
        cpu_core_hours=0.1, allocated_core_hours=0.2, wall_seconds=30.0, n_episodes=2,
        n_retries=1, n_rejected_actions=3, n_failed_steps=1, n_timeouts=0, n_successes=0,
    )
    assert cost.cost_per_success is None  # never divides by zero
    cost.to_payload()["cost_per_success"] is None
    with pytest.raises(RPRecordError, match="COST_INCOMPLETE_REASON"):
        RPValidationCostV1(
            reaction_id="RXN_TEST_0001", N_energy=0, N_gradient=0, N_Hessian=0, N_OptTS_trials=0,
            cpu_core_hours=0.0, allocated_core_hours=0.0, wall_seconds=0.0, n_episodes=0,
            n_retries=0, n_rejected_actions=0, n_failed_steps=0, n_timeouts=0, n_successes=0,
            cost_complete=False,
        )
