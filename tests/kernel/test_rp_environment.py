"""RP environment (contract §5.1) on the fake backend: every status, retry billing, budget."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pes2ts_core.contracts.rp_actions import (
    MAX_COMPONENT_A,
    RPActionError,
    RPBudget,
    ShieldDecision,
)
from pes2ts_core.contracts.rp_frozen import assert_frozen_signature
from pes2ts_core.contracts.rp_records import canonical_sha256
from pes2ts_core.contracts.rp_relax import RelaxBackendError, RelaxOutcome, RPPhysicsConfigV1
from pes2ts_core.generation.planning import rp_environment as env_mod
from pes2ts_core.generation.planning.rp_candidates import RPCandidateBuffer
from pes2ts_core.generation.planning.rp_environment import (
    RPEnvironment,
    decrement_budget,
    effective_displacement,
    kabsch_align,
    raw_constraint_violation,
    relax_step,
)
from pes2ts_core.generation.planning.rp_fake_backend import FakeRelaxBackend
from pes2ts_core.generation.planning.rp_shield import decide_action
from tests.kernel.rp_fixtures import (
    MINIMAL_ACTIVE_MASK,
    MINIMAL_TARGET_XYZ,
    make_state,
)

CONFIG = RPPhysicsConfigV1()


def _sampled(active: bool = True) -> np.ndarray:
    sampled = np.zeros((4, 3), dtype=np.float32)
    if active:
        sampled[0, 0] = 0.03
        sampled[2, 1] = -0.02
    return sampled


def _action(state, sampled=None):
    return decide_action(state, state.action_space(), _sampled() if sampled is None else sampled,
                         mean=0.0, std=0.01)


def _backend(*script, **kw) -> FakeRelaxBackend:
    return FakeRelaxBackend(target_xyz=MINIMAL_TARGET_XYZ, script=list(script), seconds_per_atom=0.0, **kw)


def _env(backend: FakeRelaxBackend, state=None, **kw) -> RPEnvironment:
    env = RPEnvironment(backend=backend, config=CONFIG, **kw)
    env.reset(make_state() if state is None else state)
    return env


def test_frozen_signatures() -> None:
    assert_frozen_signature(relax_step, "relax_step")
    assert_frozen_signature(env_mod.build_relax_request, "build_relax_request")


def test_rejected_action_is_illegal_without_qc_and_keeps_parent_frame() -> None:
    state = make_state(energy=1.0)
    backend = _backend()
    sampled = _sampled()
    sampled[1, 1] = MAX_COMPONENT_A * 2  # over cap -> rejected by the shield, never executed
    action = _action(state, sampled)
    assert action.shield_intervened
    record = relax_step(state, action, backend=backend, config=CONFIG)
    assert record.step_status == "ACTION_ILLEGAL" and backend.calls == 0
    assert record.xyz_relaxed_raw is None and record.delta_xyz_effective is None
    assert record.energy_absolute is None and record.cpu_seconds == 0.0 and record.wall_seconds == 0.0
    assert record.n_attempts == 1 and record.retry_count == 0
    assert not record.terminated and not record.truncated
    assert record.old_log_prob == action.old_log_prob and record.shield_code == "REJECT_OVER_CAP"
    assert np.array_equal(record.action_sampled, sampled)  # raw sample untouched
    assert not np.array_equal(record.xyz_proposed, state.xyz)  # proposal recorded, nothing executed
    env = _env(_backend(), state)
    nxt, rec, _ = env.step(action)
    assert rec.step_status == "ACTION_ILLEGAL" and np.array_equal(nxt.xyz, state.xyz)
    assert nxt.step_id == 1 and nxt.budget_remaining.steps == state.budget_remaining.steps - 1
    assert nxt.budget_remaining.gradient_calls == state.budget_remaining.gradient_calls


def test_converged_step_deltas_and_constraint_on_raw_frame() -> None:
    state = make_state()
    action = _action(state)
    record = relax_step(state, action, backend=_backend(), config=CONFIG)
    assert record.step_status == "CONVERGED" and record.orca_status == "CONVERGED"
    executed = action.action_executed.astype(np.float64)
    assert np.allclose(record.xyz_proposed - record.xyz_before, executed)  # delta_cmd
    raw = record.xyz_relaxed_raw
    delta_raw = raw - record.xyz_before
    assert np.allclose(record.xyz_relaxed_raw, raw)
    assert record.delta_xyz_effective is not None
    eff_direct = effective_displacement(record.xyz_before, raw)
    assert np.allclose(record.delta_xyz_effective, eff_direct)
    assert not np.allclose(delta_raw, record.delta_xyz_effective)  # Kabsch removes drift
    assert not np.allclose(record.delta_xyz_effective, executed)
    mask = np.asarray(MINIMAL_ACTIVE_MASK)
    assert raw_constraint_violation(raw, record.xyz_proposed, [0, 1, 2]) < CONFIG.constraint_epsilon_a
    assert np.allclose(raw[mask], record.xyz_proposed[mask])
    assert record.energy_absolute is not None and record.energy_relative is None  # no E0 yet
    assert record.gradient_raw.shape == (4, 3) and record.n_attempts == 1
    assert record.cpu_seconds == pytest.approx(1e-4) and record.wall_seconds >= 0.0  # fake cpu / measured wall
    assert record.request_ref == record.request_ref and len(record.evidence_ref) == 64
    assert not record.terminated and not record.truncated and record.cost_missing_reason is None


def test_energy_relative_uses_episode_start_energy() -> None:
    e0 = -3.0
    state = make_state(energy=e0, step_id=1)
    record = relax_step(state, _action(state), backend=_backend(), config=CONFIG)
    assert record.energy_relative == pytest.approx(record.energy_absolute - e0)


def test_maxiter_soft_is_accepted_with_soft_flag() -> None:
    state = make_state()
    env = _env(_backend("MAXITER_SOFT"), state)
    nxt, record, _ = env.step(_action(state))
    assert record.step_status == "MAXITER_SOFT" and not record.terminated
    assert nxt.physics_quality == "MAXITER_SOFT" and nxt.energy_absolute == record.energy_absolute


@pytest.mark.parametrize("status", ["CONSTRAINT_FAIL", "GEOMETRY_FAIL"])
def test_hard_failures_terminate_physically(status: str) -> None:
    state = make_state()
    backend = _backend(status)
    record = relax_step(state, _action(state), backend=backend, config=CONFIG)
    assert record.step_status == status and record.terminated and not record.truncated
    assert record.termination_reason == "PHYSICAL_ABORT" and record.xyz_relaxed_raw is None
    assert record.request_ref is not None and backend.calls == 1
    env = _env(_backend(status), state)
    nxt, rec, _ = env.step(_action(state))
    assert np.array_equal(nxt.xyz, state.xyz) and env.done and env.termination_reason == "PHYSICAL_ABORT"
    with pytest.raises(RPActionError) as exc:
        env.step(_action(state))
    assert exc.value.code == "EPISODE_DONE"


def test_parser_fail_and_timeout_are_censored_truncations_not_chemical_negatives() -> None:
    state = make_state()
    parser = relax_step(state, _action(state), backend=_backend("PARSER_FAIL"), config=CONFIG)
    assert parser.step_status == "PARSER_FAIL" and parser.truncated and not parser.terminated
    assert parser.termination_reason == "EXTERNAL_TRUNCATION"
    assert parser.censored_reason == "censored_host_circuit_breaker"
    timeout = relax_step(state, _action(state), backend=_backend("TIMEOUT"), config=CONFIG)
    assert timeout.step_status == "TIMEOUT" and timeout.truncated and not timeout.terminated
    assert timeout.censored_reason == "censored_timeout" and timeout.termination_reason == "EXTERNAL_TRUNCATION"
    assert timeout.cpu_seconds is None and timeout.cost_missing_reason is not None
    assert timeout.wall_seconds >= 0.0 and timeout.wall_seconds is not None  # measured by the environment


def test_backend_exception_is_an_engineering_abort() -> None:
    class Exploding(FakeRelaxBackend):
        def submit(self, request):
            raise RelaxBackendError("ORCA_UNAVAILABLE", "wsl down")

    state = make_state()
    record = relax_step(state, _action(state), backend=Exploding(target_xyz=MINIMAL_TARGET_XYZ), config=CONFIG)
    assert record.step_status == "PARSER_FAIL" and record.truncated and record.orca_status is None
    assert record.request_ref is not None and record.cost_missing_reason is not None


def test_tampered_evidence_hash_is_rejected() -> None:
    state = make_state()
    backend = _backend()

    def tamper(request):
        outcome = FakeRelaxBackend.submit(backend, request)
        evidence = dict(outcome.evidence, energy=outcome.evidence["energy"] + 1.0)
        return RelaxOutcome(evidence, outcome.evidence_sha256, outcome.attempts)

    backend.submit = tamper  # type: ignore[method-assign]
    record = relax_step(state, _action(state), backend=backend, config=CONFIG)
    assert record.step_status == "PARSER_FAIL" and record.truncated


def test_scf_retry_halves_action_is_billed_separately_and_can_recover() -> None:
    state = make_state()
    backend = _backend("SCF_FAIL", None)
    action = _action(state)
    record = relax_step(state, action, backend=backend, config=CONFIG)
    assert record.step_status == "CONVERGED" and record.n_attempts == 2 and record.retry_count == 1
    assert backend.calls == 2 and len(backend.submitted) == 2
    first, second = backend.submitted
    assert first["attempt_id"] == 1 and first["parent"]["attempt_id"] is None
    assert second["attempt_id"] == 2 and second["parent"]["attempt_id"] == 1
    assert second["parent"]["parent_evidence_sha256"] is not None
    executed = action.action_executed.astype(np.float64)
    proposed1 = np.asarray(first["source"]["xyz"])
    proposed2 = np.asarray(second["source"]["xyz"])
    assert np.allclose(proposed1 - state.xyz, executed)
    assert np.allclose(proposed2 - state.xyz, 0.5 * executed)
    assert first["request_id"] != second["request_id"]
    assert record.n_energy_eval == 1 + 9 and record.n_gradient_eval == 0 + 9  # both attempts billed
    assert record.cpu_seconds == pytest.approx(2 * backend.seconds_per_atom * 4, abs=1e-3)
    assert record.retry_count == 1 and not record.terminated
    assert np.allclose(record.xyz_relaxed_raw[np.asarray(MINIMAL_ACTIVE_MASK)], proposed2[np.asarray(MINIMAL_ACTIVE_MASK)])


def test_scf_retry_failure_and_single_attempt_config_terminate() -> None:
    state = make_state()
    record = relax_step(state, _action(state), backend=_backend("SCF_FAIL", "SCF_FAIL"), config=CONFIG)
    assert record.step_status == "SCF_FAIL" and record.terminated and record.n_attempts == 2
    assert record.termination_reason == "PHYSICAL_ABORT"
    single = relax_step(state, _action(state), backend=_backend("SCF_FAIL", "SCF_FAIL"),
                        config=RPPhysicsConfigV1(max_attempts=1))
    assert single.step_status == "SCF_FAIL" and single.terminated and single.n_attempts == 1


def test_budget_decrement_and_budget_stop() -> None:
    state = make_state()
    record = relax_step(state, _action(state), backend=_backend(), config=CONFIG)
    remaining = decrement_budget(state.budget_remaining, record)
    assert remaining is not None and remaining.steps == state.budget_remaining.steps - 1
    assert remaining.gradient_calls == state.budget_remaining.gradient_calls - record.n_gradient_eval
    assert remaining.cpu_seconds == pytest.approx(state.budget_remaining.cpu_seconds - record.cpu_seconds)
    assert decrement_budget(RPBudget(steps=1, gradient_calls=50, cpu_seconds=1.0, wall_seconds=1.0), record) is None
    assert decrement_budget(RPBudget(steps=5, gradient_calls=9, cpu_seconds=1.0, wall_seconds=1.0), record) is None
    env = _env(_backend(), max_steps=3)
    reasons = []
    for _ in range(3):
        nxt, rec, _ = env.step(_action(env.state))
        reasons.append(rec.termination_reason)
    assert reasons == [None, None, "BUDGET_STOP"] and env.done
    assert rec.terminated and not rec.truncated and nxt.budget_remaining.steps == 48 - 3  # step limit, QC budget intact
    env_grad = _env(_backend(), replace(make_state(), budget_remaining=RPBudget(
        steps=48, gradient_calls=9, cpu_seconds=60.0, wall_seconds=120.0)))
    _, rec2, _ = env_grad.step(_action(env_grad.state))
    assert rec2.termination_reason == "BUDGET_STOP" and env_grad.done


def test_kabsch_vs_raw_constraint_integrity() -> None:
    rng = np.random.default_rng(3)
    mobile = rng.normal(size=(4, 3))
    angle = 0.7
    rot = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    moved = mobile @ rot.T + np.array([0.5, -0.2, 0.1])
    aligned, rotation = kabsch_align(moved, mobile)
    assert np.allclose(aligned, mobile, atol=1e-10)
    assert np.allclose(rotation @ rotation.T, np.eye(3)) and np.isclose(np.linalg.det(rotation), 1.0)
    motion = np.zeros((4, 3))
    motion[0] = [0.1, 0.0, 0.0]
    # fitting on the static atoms only recovers the perturbation exactly (rotated into the parent frame)
    static = np.array([False, True, True, True])
    assert np.allclose(effective_displacement(mobile, moved + motion, align_mask=static), motion @ rot, atol=1e-10)
    unweighted = effective_displacement(mobile, moved + motion)
    assert 0.04 < np.linalg.norm(unweighted[0]) <= 0.1 + 1e-9
    # frozen atoms translated in the raw frame: Kabsch would hide it, the raw check must not
    state = make_state()
    action = _action(state)
    proposed = state.xyz + action.action_executed
    drifted = proposed.copy()
    drifted[np.asarray(MINIMAL_ACTIVE_MASK)] += [0.01, 0.0, 0.0]  # whole frozen set shifted
    assert raw_constraint_violation(drifted, proposed, [0, 1, 2]) >= 1e-4
    frozen_only = np.asarray(MINIMAL_ACTIVE_MASK)
    assert np.allclose(effective_displacement(proposed, drifted, align_mask=frozen_only)[frozen_only], 0.0, atol=1e-9)
    backend = _backend("CONSTRAINT_FAIL")
    record = relax_step(state, action, backend=backend, config=CONFIG)
    assert record.step_status == "CONSTRAINT_FAIL" and record.terminated


def test_converged_evidence_that_violates_raw_constraint_is_constraint_fail() -> None:
    state = make_state()
    backend = _backend()

    def drift(request):
        outcome = FakeRelaxBackend.submit(backend, request)
        xyz = np.asarray(outcome.evidence["xyz"])
        xyz[0, 0] += 1e-3  # frozen atom moved beyond epsilon, everything else "CONVERGED"
        evidence = dict(outcome.evidence, xyz=xyz.tolist())
        return RelaxOutcome(evidence, canonical_sha256(evidence), (dict(evidence),))

    backend.submit = drift  # type: ignore[method-assign]
    record = relax_step(state, _action(state), backend=backend, config=CONFIG)
    assert record.step_status == "CONSTRAINT_FAIL" and record.terminated
    assert record.termination_reason == "PHYSICAL_ABORT"


def test_controller_triggers_stagnation_and_external_stop() -> None:
    env = _env(_backend(), controller=RPCandidateBuffer())
    nxt, rec, info = env.step(_action(env.state))
    assert info["control"] is not None and rec.step_status == "CONVERGED"
    env.external_stop("EXTERNAL_TRUNCATION")
    assert env.done and env.records[-1].truncated and env.records[-1].censored_reason == "censored_cancelled"
    assert env.records[-1].termination_reason == "EXTERNAL_TRUNCATION"
    env2 = _env(_backend())
    env2.external_stop("FALLBACK_STOP")
    assert env2.done and env2.termination_reason == "FALLBACK_STOP"
    with pytest.raises(RPActionError):
        env2.external_stop("CANDIDATE_SUBMIT")
    with pytest.raises(RPActionError):
        RPEnvironment(backend=_backend(), config=CONFIG).step(_action(make_state()))


def test_shield_decision_type_and_mask_mismatch_in_step() -> None:
    assert ShieldDecision(True, "OK", np.zeros((4, 3))).legal
    state = make_state()
    action = _action(state)
    other = replace(state, active_mask=(True, False, True, True))  # type: ignore[arg-type]
    with pytest.raises(RPActionError) as exc:
        relax_step(other, action, backend=_backend(), config=CONFIG)
    assert exc.value.code == "MASK_MISMATCH"
