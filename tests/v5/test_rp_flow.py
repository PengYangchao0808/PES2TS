"""flow_adapt_round: residual head only, distinct role, KL anchor reported separately."""

from __future__ import annotations

import pytest
import torch

from pes2ts_v5.data.rp_batch import RPBatchError, build_batch
from pes2ts_v5.data.rp_rollout import collect_episode
from pes2ts_v5.training.flow_adaptation import RPFlowError, flow_adapt_round
from tests.v5.rp_testkit import (
    intent,
    make_backend,
    make_config,
    make_model,
    make_state,
    make_teacher,
)


def _flow_episodes(cfg, model, n=2):
    return [collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent(),
                            teacher=make_teacher(), role="flow", seed=i) for i in range(n)]


def test_flow_loss_touches_only_the_residual_head():
    cfg = make_config(max_steps=3)
    model = make_model(cfg)
    eps = _flow_episodes(cfg, model)
    loss, report = flow_adapt_round(model, eps, config=cfg)
    assert report["role"] == "flow" and report["n_samples"] == 6 and len(report["per_episode"]) == 2
    assert loss.requires_grad and report["loss"] > 0                      # dummy reference != teacher target
    assert report["kl_anchor"] == pytest.approx(0.0, abs=1e-9)           # zero residual == anchor mean
    loss.backward()
    model.assert_frozen_gradients_clean()
    actor_grads = {n: p.grad for n, p in model.actor.named_parameters() if p.grad is not None}
    assert torch.any(actor_grads["head.weight"] != 0) and torch.any(actor_grads["head.bias"] != 0)
    assert all(torch.all(g == 0) for n, g in actor_grads.items() if not n.startswith("head"))  # zero head
    assert all(p.grad is None for p in model.critic.parameters())
    assert all(p.grad is None for p in model.frozen_parameters())


def test_flow_role_is_rejected_by_the_ppo_batch_builder():
    cfg = make_config(max_steps=2)
    model = make_model(cfg)
    ep = _flow_episodes(cfg, model, n=1)[0]
    with pytest.raises(RPBatchError, match="ROLE_REJECTED"):
        build_batch([ep], config=cfg.ppo, batch_id="f")
    with pytest.raises(RPFlowError, match="ROLE_INVALID"):
        flow_adapt_round(model, [collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent())],
                         config=cfg)
    with pytest.raises(RPFlowError, match="FLOW_NO_EPISODES"):
        flow_adapt_round(model, [], config=cfg)


def test_flow_round_without_teacher_samples_returns_zero_loss():
    cfg = make_config(max_steps=2)
    model = make_model(cfg)
    ep = collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent(), role="flow")
    loss, report = flow_adapt_round(model, [ep], config=cfg)
    assert report["n_samples"] == 0 and float(loss) == 0.0 and loss.requires_grad
