"""L1/L3 tests: relax request/evidence contracts, frozen signatures, fake backend."""

from __future__ import annotations

import numpy as np
import pytest

from pes2ts_core.contracts.rp_actions import (
    ACTION_STD_A,
    RPActionError,
    RPActionSpace,
    RPActionV1,
    gaussian_log_prob,
)
from pes2ts_core.contracts.rp_frozen import (
    FROZEN_SIGNATURES,
    FrozenSignatureError,
    assert_frozen_signature,
    signature_issues,
)
from pes2ts_core.contracts.rp_records import RPRecordError
from pes2ts_core.contracts.rp_relax import (
    EVIDENCE_SCHEMA_VERSION,
    REQUEST_SCHEMA_VERSION,
    RelaxBackend,
    RelaxBackendError,
    RelaxOutcome,
    RPPhysicsConfigV1,
    build_relax_request,
    check_backend,
    validate_relax_evidence_v1,
    validate_relax_request,
)
from pes2ts_core.generation.planning.rp_fake_backend import (
    BOHR_PER_ANGSTROM,
    FakeRelaxBackend,
    harmonic_energy_gradient,
)
from tests.kernel.rp_fixtures import (
    MINIMAL_ACTIVE_MASK,
    MINIMAL_ATOMIC_NUMBERS,
    MINIMAL_TARGET_XYZ,
    MINIMAL_XYZ,
    make_state,
)

CONFIG = RPPhysicsConfigV1()


def _legal_action(delta: np.ndarray) -> RPActionV1:
    space = RPActionSpace(MINIMAL_ATOMIC_NUMBERS, MINIMAL_ACTIVE_MASK)
    sampled = np.zeros((4, 3), dtype=np.float32)
    sampled[space.mask] = np.asarray(delta, dtype=np.float32).reshape(space.n_active, 3)
    return RPActionV1(
        action_sampled=sampled, action_mean_old=np.zeros((4, 3), dtype=np.float32),
        action_std_old=np.full((4, 3), ACTION_STD_A, dtype=np.float32),
        old_log_prob=gaussian_log_prob(sampled, np.zeros((4, 3)), ACTION_STD_A, space.component_mask),
        action_executed=sampled.copy(), shield_intervened=False, shield_code="OK",
        active_mask=MINIMAL_ACTIVE_MASK, action_space_sha256=space.action_space_sha256,
    )


def _rejected_action() -> RPActionV1:
    space = RPActionSpace(MINIMAL_ATOMIC_NUMBERS, MINIMAL_ACTIVE_MASK)
    sampled = np.zeros((4, 3), dtype=np.float32)
    sampled[0, 0] = np.nan
    return RPActionV1(
        action_sampled=sampled, action_mean_old=np.zeros((4, 3), dtype=np.float32),
        action_std_old=np.full((4, 3), ACTION_STD_A, dtype=np.float32), old_log_prob=None,
        action_executed=None, shield_intervened=True, shield_code="REJECT_NONFINITE",
        active_mask=MINIMAL_ACTIVE_MASK, action_space_sha256=space.action_space_sha256,
    )


# --- frozen signatures -------------------------------------------------------


def test_frozen_signature_table_names_and_build_relax_request():
    assert set(FROZEN_SIGNATURES) == {"select_active_core", "build_relax_request", "relax_step",
                                      "teacher_at_step", "score_trajectory", "ppo_loss"}
    assert_frozen_signature(build_relax_request, "build_relax_request")


def test_frozen_signature_drift_is_detected():
    def relax_step(state, action, backend, config):  # backend/config must be keyword-only
        return None

    issues = signature_issues(relax_step, "relax_step")
    assert any("kind" in i for i in issues)
    with pytest.raises(FrozenSignatureError):
        assert_frozen_signature(relax_step, "relax_step")

    def ppo_loss(batch, new_policy, values, config):  # type: ignore[no-untyped-def]
        return None

    assert signature_issues(ppo_loss, "ppo_loss")
    assert signature_issues(lambda batch, *, new_policy, values, config: None, "ppo_loss") == []


# --- request ----------------------------------------------------------------


def test_build_relax_request_freezes_active_atoms_and_binds_hashes():
    state = make_state()
    action = _legal_action(np.array([0.01, -0.01, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, -0.02]))
    req = build_relax_request(state, action, CONFIG, attempt_id=1)
    assert validate_relax_request(req) == []
    assert req["schema_version"] == REQUEST_SCHEMA_VERSION
    assert req["active_atoms"] == [0, 1, 2]
    proposed = np.asarray(req["source"]["xyz"])  # type: ignore[index]
    assert np.allclose(proposed, MINIMAL_XYZ + action.action_executed.astype(np.float64))
    assert req["method"]["threads"] == 1 and req["method"]["maxiter"] == 25  # type: ignore[index]
    assert req["parent"]["state_sha256"] == state.state_sha256()  # type: ignore[index]
    assert req["parent"]["action_space_sha256"] == action.action_space_sha256  # type: ignore[index]
    # tampering breaks the request hash
    bad = dict(req)
    bad["active_atoms"] = [0, 1]
    assert "request_sha256 mismatch" in validate_relax_request(bad)


def test_rejected_action_cannot_build_a_request():
    with pytest.raises(RPActionError, match="ACTION_REJECTED"):
        build_relax_request(make_state(), _rejected_action(), CONFIG)


def test_config_validation():
    with pytest.raises(RPActionError):
        RPPhysicsConfigV1(threads=4)
    with pytest.raises(RPActionError):
        RPPhysicsConfigV1(max_attempts=3)
    cfg = RPPhysicsConfigV1(wall_timeout_s=30.0)
    assert RPPhysicsConfigV1.from_payload(cfg.to_payload()).to_payload() == cfg.to_payload()


# --- fake backend + evidence ---------------------------------------------------


def _backend(**kw) -> FakeRelaxBackend:
    return FakeRelaxBackend(target_xyz=MINIMAL_TARGET_XYZ, **kw)


def test_fake_backend_satisfies_protocol_and_is_refused_in_production():
    backend = _backend()
    assert isinstance(backend, RelaxBackend) and backend.kind == "fake"
    req = build_relax_request(make_state(), _legal_action(np.zeros(9)), CONFIG)
    with pytest.raises(RelaxBackendError, match="FAKE_BACKEND_IN_PRODUCTION"):
        check_backend(req, backend, allow_fake=False)
    check_backend(req, backend, allow_fake=True)
    with pytest.raises(RPRecordError, match="REQUEST_INVALID"):
        check_backend({"schema_version": REQUEST_SCHEMA_VERSION}, backend, allow_fake=True)


def test_fake_converged_evidence_validates_and_freezes_active_atoms():
    backend = _backend()
    req = build_relax_request(make_state(), _legal_action(np.zeros(9)), CONFIG)
    out = backend.submit(req)
    assert isinstance(out, RelaxOutcome)
    assert validate_relax_evidence_v1(out.evidence, request=req) == []
    assert out.evidence["schema_version"] == EVIDENCE_SCHEMA_VERSION
    assert out.evidence["kind"] == "fake" and out.evidence["status"] == "CONVERGED"
    xyz = np.asarray(out.evidence["xyz"])  # type: ignore[index]
    assert np.allclose(xyz[[0, 1, 2]], MINIMAL_XYZ[[0, 1, 2]])  # frozen core
    assert not np.allclose(xyz[3], MINIMAL_XYZ[3])  # spectator relaxed toward target


@pytest.mark.parametrize("status", ["SCF_FAIL", "TIMEOUT", "PARSER_FAIL", "GEOMETRY_FAIL"])
def test_fake_failures_are_typed_and_keep_error_record(status):
    out = _backend(script=[status]).submit(
        build_relax_request(make_state(), _legal_action(np.zeros(9)), CONFIG))
    assert out.evidence["status"] == status
    assert out.evidence["error"]["code"] == status  # type: ignore[index]
    assert validate_relax_evidence_v1(out.evidence) == []
    assert out.evidence["xyz"] is None  # no frame -> nothing to accept


def test_fake_maxiter_soft_is_not_converged_and_constraint_fail_is_caught():
    req = build_relax_request(make_state(), _legal_action(np.zeros(9)), CONFIG)
    soft = _backend(script=["MAXITER_SOFT"]).submit(req)
    assert soft.evidence["status"] == "MAXITER_SOFT"
    assert validate_relax_evidence_v1(soft.evidence, request=req) == []
    bad = _backend(script=["CONSTRAINT_FAIL"]).submit(req)
    assert bad.evidence["status"] == "CONSTRAINT_FAIL"
    assert any("frozen active atoms" in i for i in
               validate_relax_evidence_v1(bad.evidence, request=req))


def test_validator_rejects_exit0_without_convergence_and_cross_frame_gradient():
    req = build_relax_request(make_state(), _legal_action(np.zeros(9)), CONFIG)
    ev = dict(_backend().submit(req).evidence)
    ev["opt_converged"] = False
    assert any("CONVERGED requires" in i for i in validate_relax_evidence_v1(ev))
    ev = dict(_backend().submit(req).evidence)
    ev["gradient_frame_id"] = 999
    assert any("same frame" in i for i in validate_relax_evidence_v1(ev))
    ev = dict(_backend().submit(req).evidence)
    ev["request_sha256"] = "0" * 64
    assert any("does not bind" in i for i in validate_relax_evidence_v1(ev, request=req))


def test_harmonic_gradient_matches_central_finite_difference():
    xyz = MINIMAL_XYZ + 0.03
    _, grad = harmonic_energy_gradient(xyz, MINIMAL_TARGET_XYZ, k=1.5)
    h = 1e-5
    for i, c in ((0, 0), (3, 2)):
        plus = xyz.copy()
        minus = xyz.copy()
        plus[i, c] += h
        minus[i, c] -= h
        fd = (harmonic_energy_gradient(plus, MINIMAL_TARGET_XYZ, 1.5)[0]
              - harmonic_energy_gradient(minus, MINIMAL_TARGET_XYZ, 1.5)[0]) / (2 * h)
        assert grad[i, c] == pytest.approx(fd / BOHR_PER_ANGSTROM, rel=1e-6, abs=1e-9)


def test_scripted_sequence_and_default_converged():
    backend = _backend(script=["SCF_FAIL", "CONVERGED", None])
    for _ in range(4):
        backend.submit(build_relax_request(make_state(), _legal_action(np.zeros(9)), CONFIG))
    assert backend.calls == 4 and len(backend.submitted) == 4
