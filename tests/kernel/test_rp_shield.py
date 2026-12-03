"""RP chemical Shield: typed rejections (never clamp), untouched raw sample / log-prob."""

from __future__ import annotations

import numpy as np
import pytest

from pes2ts_core.contracts.rp_actions import (
    ACTION_STD_A,
    MAX_COMPONENT_A,
    SHIELD_OK,
    SHIELD_REJECT_COLLISION,
    SHIELD_REJECT_MASK_MISMATCH,
    SHIELD_REJECT_NONFINITE,
    SHIELD_REJECT_OFF_CORE,
    SHIELD_REJECT_OVER_CAP,
    RPActionError,
    RPActionV1,
    gaussian_log_prob,
)
from pes2ts_core.generation.planning.rp_shield import RPChemicalShield, decide_action, shield_action
from tests.kernel.rp_fixtures import MINIMAL_XYZ, make_state


def _zero() -> np.ndarray:
    return np.zeros((4, 3), dtype=np.float32)


def test_legal_action_is_executed_verbatim() -> None:
    state = make_state()
    space = state.action_space()
    sampled = _zero()
    sampled[0, 0] = 0.05
    decision = shield_action(state, space, sampled, mean=0.0, std=ACTION_STD_A)
    assert decision.legal and decision.shield_code == SHIELD_OK
    assert np.array_equal(decision.action_executed, sampled)
    assert decision.action_executed is not sampled  # copy, raw sample untouched


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda a: a.__setitem__((0, 1), MAX_COMPONENT_A + 1e-6), SHIELD_REJECT_OVER_CAP),
        (lambda a: a.__setitem__((2, 2), -MAX_COMPONENT_A - 1e-3), SHIELD_REJECT_OVER_CAP),
        (lambda a: a.__setitem__((3, 0), 1e-9), SHIELD_REJECT_OFF_CORE),
        (lambda a: a.__setitem__((1, 1), np.nan), SHIELD_REJECT_NONFINITE),
        (lambda a: a.__setitem__((3, 2), np.inf), SHIELD_REJECT_NONFINITE),
    ],
)
def test_typed_rejections(mutate, code) -> None:
    state = make_state()
    sampled = _zero()
    mutate(sampled)
    decision = shield_action(state, state.action_space(), sampled, mean=0.0, std=ACTION_STD_A)
    assert not decision.legal and decision.shield_code == code
    assert decision.action_executed is None  # never clamped, never executed
    assert decision.detail


def test_collision_rejection_is_within_the_cap() -> None:
    xyz = MINIMAL_XYZ.copy()
    xyz[2] = [-0.62, 0.10, 0.0]  # H2 0.62 Å from C1 (catastrophic below 0.45 * (0.31 + 0.76) = 0.48)
    state = make_state(xyz=xyz)
    sampled = _zero()
    sampled[2, 0] = 0.15  # H2 pushed to 0.47 Å -> collision, |component| <= cap
    decision = shield_action(state, state.action_space(), sampled, mean=0.0, std=ACTION_STD_A)
    assert decision.shield_code == SHIELD_REJECT_COLLISION and "(1, 2)" in decision.detail
    sampled[2, 0] = -0.15  # pulling apart is legal
    assert shield_action(state, state.action_space(), sampled, mean=0.0, std=ACTION_STD_A).legal


def test_cap_boundary_is_legal_and_mask_mismatch_is_typed() -> None:
    state = make_state()
    sampled = _zero()
    sampled[0, 0] = MAX_COMPONENT_A  # exactly at cap -> legal (strict >)
    assert shield_action(state, state.action_space(), sampled, mean=0.0, std=1.0).legal
    other = make_state()
    mismatched = np.zeros((5, 3), dtype=np.float32)
    decision = shield_action(other, other.action_space(), mismatched, mean=0.0, std=1.0)
    assert decision.shield_code == SHIELD_REJECT_MASK_MISMATCH
    space = type(other.action_space())(other.atomic_numbers, (True, False, False, False))
    assert shield_action(other, space, _zero(), mean=0.0, std=1.0).shield_code == SHIELD_REJECT_MASK_MISMATCH


def test_collision_checks_proposed_geometry_and_reports_parent_overlap() -> None:
    state = make_state(xyz=MINIMAL_XYZ.copy())
    xyz = state.xyz.copy()
    xyz[0] = [0.3, 0.0, 0.0]  # parent frame already overlapping (H0-C1 0.3 Å)
    bad_parent = make_state(xyz=xyz)
    tiny = _zero()
    tiny[:3] = 1e-4  # active atoms only
    decision = shield_action(bad_parent, bad_parent.action_space(), tiny, mean=0.0, std=1.0,
                             previous_xyz=xyz)
    assert decision.shield_code == SHIELD_REJECT_COLLISION
    assert "already present in parent frame" in decision.detail


def test_decide_action_keeps_raw_sample_and_old_log_prob() -> None:
    state = make_state()
    space = state.action_space()
    rng = np.random.default_rng(1)
    mean = rng.normal(0.0, 1e-3, size=(4, 3)).astype(np.float32)
    mean[3] = 0.0
    sampled = (mean + 0.01 * rng.normal(size=(4, 3))).astype(np.float32)
    sampled[3] = 0.0
    action = decide_action(state, space, sampled, mean=mean, std=ACTION_STD_A)
    assert isinstance(action, RPActionV1) and not action.shield_intervened
    expected = gaussian_log_prob(sampled, mean, np.full((4, 3), ACTION_STD_A, np.float32), space.component_mask)
    assert action.old_log_prob == pytest.approx(expected)
    assert np.array_equal(action.action_sampled, sampled)
    sampled_over = sampled.copy()
    sampled_over[1, 2] = 0.5
    rejected = decide_action(state, space, sampled_over, mean=mean, std=ACTION_STD_A)
    assert rejected.shield_intervened and rejected.shield_code == SHIELD_REJECT_OVER_CAP
    assert rejected.action_executed is None
    assert rejected.old_log_prob == pytest.approx(gaussian_log_prob(
        sampled_over, mean, np.full((4, 3), ACTION_STD_A, np.float32), space.component_mask))
    nan_sample = sampled.astype(np.float64)
    nan_sample[0, 0] = np.nan
    nonfinite = decide_action(state, space, nan_sample, mean=mean, std=ACTION_STD_A)
    assert nonfinite.shield_code == SHIELD_REJECT_NONFINITE and nonfinite.old_log_prob is None


def test_shield_configuration_and_shape_errors() -> None:
    with pytest.raises(RPActionError) as exc:
        RPChemicalShield(collision_factor=1.5)
    assert exc.value.code == "SHIELD_CONFIG_INVALID"
    with pytest.raises(RPActionError) as exc:
        decide_action(make_state(), make_state().action_space(), np.zeros((4, 2)), mean=0.0, std=1.0)
    assert exc.value.code == "ACTION_SHAPE"
