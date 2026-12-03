"""rp_views: future-leak sentinels, mask crosswalk, explicit masks, cache keys per view."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pes2ts_core.contracts.rp_actions import FORBIDDEN_ACTOR_FIELDS
from pes2ts_v5.data.forward_view_build import IntentRecord
from pes2ts_v5.data.rp_views import (
    RPViewError,
    assert_no_future,
    build_actor_view,
    build_critic_view,
    build_teacher_view,
)
from tests.v5.rp_testkit import Z, intent, make_state


def test_actor_view_builds_and_every_forbidden_field_is_refused():
    view = build_actor_view(state=make_state(energy=-1.0), intent=intent())
    assert set(view.forward_view) >= {"pos", "key_index", "edge_index"}
    assert "pair_index" not in view.forward_view                 # supervision never reaches the A0 forward
    assert view.active_mask.tolist() == [True, True, True, False]
    assert view.gradient_mask and view.gradient.shape == (4, 3)
    assert view.partial_charge is None and view.partial_charge_mask is None   # missing -> None, not zeros
    assert not view.wiberg_mask and view.wiberg is None
    assert view.process_pred is None and view.global_scalars[-1] == 0.0
    payload = view.to_payload()
    assert_no_future(payload, view="actor")
    for key in FORBIDDEN_ACTOR_FIELDS:
        with pytest.raises(RPViewError, match="FUTURE_LEAK"):
            assert_no_future({**payload, key: 0.1}, view="actor")
    for key in ("d_t", "causal_progress_signed", "energy_x0", "y_teacher", "reward_total"):
        with pytest.raises(RPViewError):
            assert_no_future({**payload, key: 1}, view="actor")
    with pytest.raises(RPViewError):                              # nested leak (forward view)
        assert_no_future({**payload, "forward_view": {**view.forward_view, "future_frames": 1}}, view="actor")


def test_critic_may_see_progress_but_never_future_truth():
    actor = build_actor_view(state=make_state(), intent=intent())
    critic = build_critic_view(actor, causal_progress=0.3, d_t=0.2, d_t_valid=True)
    assert_no_future(critic.to_payload(), view="critic")
    for key in ("reference_arc_length", "reference_ts", "final_score", "irc_result", "target_active_action"):
        with pytest.raises(RPViewError):
            assert_no_future({**critic.to_payload(), key: 0}, view="critic")
    with pytest.raises(RPViewError):
        assert_no_future({**critic.to_payload(), "causal_progress": 0.1}, view="actor")


def test_energy_reference_must_be_start_and_rp_must_be_inside_key_set():
    with pytest.raises(RPViewError, match="ENERGY_REFERENCE_FORBIDDEN"):
        build_actor_view(state=make_state(), intent=intent(), energy_reference="x0")
    wide = IntentRecord(curve_id="c", direction="fwd", atoms=Z, orders={(0, 1): (1.0, 0.0), (0, 2): (0.0, 1.0)},
                        delta_b={(0, 1): -1.0}, cv_coordinates=((0, 1),))   # key set {0,1} misses RP atom 2
    with pytest.raises(RPViewError, match="RP_MASK_NOT_SUBSET_OF_KEY"):
        build_actor_view(state=make_state(), intent=wide)
    view = build_actor_view(state=make_state(), intent=intent(),
                            wiberg=torch.tensor([[0.9]]), process_pred=torch.tensor([0.1, 0.2, 0.1]))
    assert view.wiberg_mask and view.global_scalars[-1] == 1.0


def test_cache_keys_differ_per_view_and_follow_state():
    actor = build_actor_view(state=make_state(), intent=intent())
    critic = build_critic_view(actor, causal_progress=0.0, d_t=0.0, d_t_valid=False)
    critic2 = build_critic_view(actor, causal_progress=0.9, d_t=0.0, d_t_valid=False)
    teacher = build_teacher_view(make_state(), target_active_action=np.zeros((4, 3)), causal_progress=0.0)
    keys = {actor.cache_key, critic.cache_key, critic2.cache_key, teacher.cache_key}
    assert len(keys) == 4
    later = build_actor_view(state=make_state(step_id=1), intent=intent())
    assert later.cache_key != actor.cache_key
    assert torch.all(teacher.target_active_action[3] == 0)        # teacher target masked to the RP core


def test_sentinel_rejects_unknown_view():
    with pytest.raises(RPViewError):
        assert_no_future({}, view="actor2")
