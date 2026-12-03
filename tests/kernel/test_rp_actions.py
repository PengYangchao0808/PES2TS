"""L1 tests for the frozen RP action/state contracts (RP-RL Contract v1 §2–§3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pes2ts_core.contracts.rp_actions import (
    ACTION_STD_A,
    MAX_COMPONENT_A,
    RPActionError,
    RPActionSpace,
    RPActionV1,
    gaussian_log_prob,
)
from tests.kernel.rp_fixtures import MINIMAL_ACTIVE_MASK, MINIMAL_ATOMIC_NUMBERS, make_state

MASK = np.asarray(MINIMAL_ACTIVE_MASK, dtype=bool)


def _action(sampled, *, mean=None, legal=True, code="OK") -> RPActionV1:
    sampled = np.asarray(sampled, dtype=np.float32)
    mean = np.zeros_like(sampled) if mean is None else np.asarray(mean, dtype=np.float32)
    space = RPActionSpace(MINIMAL_ATOMIC_NUMBERS, MINIMAL_ACTIVE_MASK)
    return RPActionV1(
        action_sampled=sampled,
        action_mean_old=mean,
        action_std_old=np.full(sampled.shape, ACTION_STD_A, dtype=np.float32),
        old_log_prob=gaussian_log_prob(sampled, mean, ACTION_STD_A, space.component_mask),
        action_executed=sampled.copy() if legal else None,
        shield_intervened=not legal,
        shield_code=code,
        active_mask=MINIMAL_ACTIVE_MASK,
        action_space_sha256=space.action_space_sha256,
    )


def test_action_space_sha_is_stable_and_binds_mask_and_z():
    a = RPActionSpace(MINIMAL_ATOMIC_NUMBERS, MINIMAL_ACTIVE_MASK)
    b = RPActionSpace(MINIMAL_ATOMIC_NUMBERS, MINIMAL_ACTIVE_MASK)
    assert a.action_space_sha256 == b.action_space_sha256
    c = RPActionSpace(MINIMAL_ATOMIC_NUMBERS, (True, True, False, True))
    assert c.action_space_sha256 != a.action_space_sha256
    assert a.n_active == 3 and a.component_mask.shape == (4, 3)
    assert int(a.component_mask.sum()) == 9
    roundtrip = RPActionSpace.from_payload(a.to_payload())
    assert roundtrip == a


@pytest.mark.parametrize("mask", [(False, False, False, False), (True, True)])
def test_action_space_rejects_empty_or_misaligned_mask(mask):
    with pytest.raises(RPActionError):
        RPActionSpace(MINIMAL_ATOMIC_NUMBERS, mask)


def test_gaussian_log_prob_matches_hand_calculation():
    rng = np.random.default_rng(0)
    mean = rng.normal(scale=1e-3, size=(4, 3)).astype(np.float32)
    sample = (mean + rng.normal(scale=ACTION_STD_A, size=(4, 3))).astype(np.float64)
    mean = mean.astype(np.float64)
    sample[~MASK] = 0.0
    mean[~MASK] = 0.0
    got = gaussian_log_prob(sample, mean, ACTION_STD_A, np.repeat(MASK[:, None], 3, axis=1))
    z = ((sample - mean) / ACTION_STD_A)[np.repeat(MASK[:, None], 3, axis=1)]
    k = z.size
    expected = -0.5 * float(np.sum(z * z)) - 0.5 * k * math.log(2 * math.pi) - k * math.log(ACTION_STD_A)
    assert got == pytest.approx(expected, abs=1e-9)
    # Non-core components never contribute: perturbing them changes nothing.
    sample2 = sample.copy()
    sample2[~MASK] = 123.0
    mean2 = mean.copy()
    mean2[~MASK] = -7.0
    assert gaussian_log_prob(sample2, mean2, ACTION_STD_A, np.repeat(MASK[:, None], 3, axis=1)) == got


def test_gaussian_log_prob_rejects_bad_std_and_nonfinite():
    space = RPActionSpace(MINIMAL_ATOMIC_NUMBERS, MINIMAL_ACTIVE_MASK)
    a = np.zeros((4, 3))
    with pytest.raises(RPActionError, match="STD_INVALID"):
        gaussian_log_prob(a, a, np.zeros((4, 3)), space.component_mask)
    bad = a.copy()
    bad[0, 0] = np.nan
    with pytest.raises(RPActionError, match="LOGPROB_NONFINITE"):
        gaussian_log_prob(bad, a, np.full((4, 3), ACTION_STD_A), space.component_mask)


def test_legal_action_must_execute_the_raw_sample():
    sampled = np.zeros((4, 3), dtype=np.float32)
    sampled[0] = (0.01, -0.02, 0.0)
    act = _action(sampled)
    assert np.array_equal(act.action_executed, act.action_sampled)
    assert act.shield_intervened is False
    with pytest.raises(RPActionError, match="EXECUTED_NOT_SAMPLED"):
        RPActionV1(
            action_sampled=sampled, action_mean_old=np.zeros((4, 3)), action_std_old=np.ones((4, 3)),
            old_log_prob=0.0, action_executed=sampled * 0.5,  # clamp would be exactly this
            shield_intervened=False, shield_code="OK", active_mask=MINIMAL_ACTIVE_MASK,
            action_space_sha256="x",
        )


def test_rejected_action_has_no_executed_copy_and_keeps_raw_probability():
    sampled = np.zeros((4, 3), dtype=np.float32)
    sampled[0, 0] = MAX_COMPONENT_A + 1e-6
    act = _action(sampled, legal=False, code="REJECT_OVER_CAP")
    assert act.action_executed is None and act.shield_intervened
    assert math.isfinite(act.old_log_prob)  # raw sample probability is preserved
    with pytest.raises(RPActionError, match="EXECUTED_ON_REJECT"):
        RPActionV1(
            action_sampled=sampled, action_mean_old=np.zeros((4, 3)),
            action_std_old=np.ones((4, 3)), old_log_prob=0.0, action_executed=sampled,
            shield_intervened=True, shield_code="REJECT_OVER_CAP",
            active_mask=MINIMAL_ACTIVE_MASK, action_space_sha256="x",
        )


def test_state_payload_is_json_safe_and_hashable():
    state = make_state(energy=-1.5)
    payload = state.to_payload()
    assert payload["schema_version"] == "pes2ts_rp_physical_state_v1"
    assert state.state_sha256() == make_state(energy=-1.5).state_sha256()
    assert state.state_sha256() != make_state(energy=-1.6).state_sha256()
    assert state.action_space().action_space_sha256 == RPActionSpace(
        MINIMAL_ATOMIC_NUMBERS, MINIMAL_ACTIVE_MASK).action_space_sha256
    # Missing observation is None, never zero.
    assert make_state().energy_absolute is None and make_state().gradient is None


def test_state_rejects_negative_step_and_mask_mismatch():
    with pytest.raises(RPActionError, match="STEP_INVALID"):
        make_state(step_id=-1)
    base = make_state()
    with pytest.raises(RPActionError, match="MASK_SHAPE"):
        type(base)(**{f: getattr(base, f) for f in base.__slots__} | {"active_mask": (True, True)})
    xyz = base.xyz.copy()
    xyz[0, 0] = np.inf
    with pytest.raises(RPActionError, match="XYZ_NONFINITE"):
        type(base)(**{f: getattr(base, f) for f in base.__slots__} | {"xyz": xyz})


def test_partial_charge_requires_explicit_mask():
    base = make_state()
    with pytest.raises(RPActionError, match="CHARGE_MASK_MISSING"):
        type(base)(**{f: getattr(base, f) for f in base.__slots__} | {"partial_charge": np.zeros(4)})
