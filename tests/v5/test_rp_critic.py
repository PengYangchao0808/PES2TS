"""RPCritic: separate privileged view, no future info, zero init, learnable."""

from __future__ import annotations

import pytest
import torch

from pes2ts_v5.data.rp_views import build_actor_view, build_critic_view
from pes2ts_v5.models.rp_rl import RPCritic
from pes2ts_v5.models.rp_rl.critic import N_PRIVILEGED, PRIVILEGED_SCALARS
from tests.v5.rp_testkit import XYZ, intent, make_config, make_model, make_state


def test_privileged_block_has_the_contract_columns_in_order():
    assert PRIVILEGED_SCALARS[:3] == ("causal_progress", "d_t", "d_t_valid")
    assert "energy_relative" in PRIVILEGED_SCALARS and N_PRIVILEGED == len(PRIVILEGED_SCALARS)


def test_critic_consumes_frozen_pooled_features_and_privileged_scalars():
    model = make_model(make_config())
    actor_view = build_actor_view(state=make_state(energy=-1.5), intent=intent())
    view = build_critic_view(actor_view, causal_progress=0.42, d_t=0.1, d_t_valid=True)
    assert view.privileged.shape == (N_PRIVILEGED,)
    assert view.privileged[0] == 0.42 and view.privileged[1] == 0.1 and view.privileged[2] == 1.0
    assert view.privileged[PRIVILEGED_SCALARS.index("energy_relative")] == 0.0   # start-referenced
    assert view.privileged[PRIVILEGED_SCALARS.index("energy_valid")] == 1.0
    assert view.cache_key != actor_view.cache_key
    v = model.value(view)
    assert v.shape == () and float(v.detach()) == pytest.approx(0.0, abs=1e-7)  # zero-initialised head
    moved = XYZ.copy()
    moved[0, 0] = 1.2
    view2 = build_critic_view(build_actor_view(state=make_state(xyz=moved), intent=intent()),
                              causal_progress=0.0, d_t=0.0, d_t_valid=False)
    feats_a = model.critic.features(node_h=model.reference(view.actor).node_h, graph_z=None,
                                    active_mask=view.actor.active_mask, privileged=view.privileged[None])
    feats_b = model.critic.features(node_h=model.reference(view2.actor).node_h, graph_z=None,
                                    active_mask=view2.actor.active_mask, privileged=view2.privileged[None])
    assert not torch.allclose(feats_a[:, :96], feats_b[:, :96])       # frozen node features react to xyz
    assert not torch.allclose(feats_a[:, -N_PRIVILEGED:], feats_b[:, -N_PRIVILEGED:])


def test_critic_is_trainable_and_learns_a_scalar_target():
    model = make_model(make_config())
    view = build_critic_view(build_actor_view(state=make_state(energy=-1.0), intent=intent()),
                             causal_progress=0.5, d_t=0.0, d_t_valid=True)
    opt = torch.optim.Adam(model.critic.parameters(), lr=1e-2)
    for _ in range(200):
        opt.zero_grad()
        ((model.value(view) - 2.0) ** 2).backward()
        opt.step()
    assert abs(float(model.value(view).detach()) - 2.0) < 0.1
    assert all(p.requires_grad for p in model.critic.parameters())
    assert isinstance(model.critic, RPCritic)


def test_critic_rejects_wrong_privileged_width():
    model = make_model(make_config())
    with pytest.raises(Exception, match="CRITIC_INPUT"):
        model.critic(node_h=None, graph_z=None, active_mask=torch.tensor([True, True, True, False]),
                     privileged=torch.zeros(1, 3))
