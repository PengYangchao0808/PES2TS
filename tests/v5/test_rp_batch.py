"""RPOnPolicyBatch: padding masked, reuse rejected, role rejected, seeded minibatch order."""

from __future__ import annotations

import pytest
import torch

from pes2ts_v5.data.rp_batch import RPBatchError, build_batch
from pes2ts_v5.data.rp_rollout import collect_episode
from tests.v5.rp_testkit import (
    intent,
    make_backend,
    make_config,
    make_model,
    make_state,
    make_teacher,
)


def _episodes(cfg, model, n=2, steps=(3, 1), teacher=None):
    eps = []
    for i in range(n):
        c = make_config(max_steps=steps[i], batch=cfg.rollout.episodes_per_batch, seed=cfg.seed)
        eps.append(collect_episode(model, make_state(), make_backend(), config=c, intent=intent(),
                                   teacher=teacher or make_teacher(), seed=i))
    return eps


def test_batch_pads_masks_and_detaches():
    cfg = make_config(max_steps=3, batch=2)
    model = make_model(cfg)
    eps = _episodes(cfg, model)
    batch = build_batch(eps, config=cfg.ppo, batch_id="b0", order_seed=1)
    assert batch.actions.shape == (2, 3, 4, 3) and batch.mask.sum() == 4
    assert batch.mask.tolist() == [[True, True, True], [True, False, False]]
    assert torch.all(batch.actions[1, 1:] == 0) and not batch.old_log_prob.requires_grad
    assert not batch.advantages.requires_grad and not batch.old_values.requires_grad
    assert torch.equal(batch.anchor_log_prob, batch.old_log_prob)
    assert batch.component_mask[0, 3].tolist() == [False, False, False]
    assert torch.all(batch.advantages[~batch.mask] == 0)
    # GAE of the 1-step episode that ends with BUDGET_STOP (terminated): A = r - V
    assert float(batch.advantages[1, 0]) == pytest.approx(float(batch.rewards[1, 0] - batch.old_values[1, 0]), abs=1e-6)
    assert batch.n_valid == 4 and batch.describe()["n_valid"] == 4


def test_consumed_or_stale_batches_are_rejected():
    cfg = make_config(max_steps=2)
    model = make_model(cfg)
    batch = build_batch(_episodes(cfg, model, n=1, steps=(2,)), config=cfg.ppo, batch_id="b1")
    batch.assert_fresh(model.policy_version)
    batch.mark_consumed()
    with pytest.raises(RPBatchError, match="BATCH_CONSUMED"):
        batch.assert_fresh(model.policy_version)
    batch2 = build_batch(_episodes(cfg, model, n=1, steps=(2,)), config=cfg.ppo, batch_id="b2")
    with torch.no_grad():
        model.actor.head.bias.add_(1e-3)
    with pytest.raises(RPBatchError, match="POLICY_VERSION_MISMATCH"):
        batch2.assert_fresh(model.policy_version)
    with pytest.raises(RPBatchError):
        build_batch([], config=cfg.ppo, batch_id="empty")


def test_minibatch_order_is_seeded_and_sub_batch_is_consistent():
    cfg = make_config(max_steps=3, batch=2)
    model = make_model(cfg)
    batch = build_batch(_episodes(cfg, model), config=cfg.ppo, batch_id="b3", order_seed=7)
    mbs = batch.minibatch_order(0, 3)
    ids = torch.cat(mbs)
    assert sorted(ids.tolist()) == [0, 1, 2, 3] and len(mbs) == 2
    assert [m.tolist() for m in batch.minibatch_order(0, 3)] == [m.tolist() for m in mbs]   # fixed
    assert [m.tolist() for m in batch.minibatch_order(1, 3)] != [m.tolist() for m in mbs]  # per epoch
    sub = batch.minibatch(mbs[0])
    assert sub.actions.shape == (3, 1, 4, 3) and sub.mask.all()
    coord = batch.flat_index()[mbs[0]]
    for row, (b, t) in enumerate(coord.tolist()):
        assert torch.equal(sub.actions[row, 0], batch.actions[b, t])
        assert sub.views[row][0] is batch.views[b][t]
        assert torch.equal(sub.component_mask[row], batch.component_mask[b])


def test_flow_role_is_rejected_by_ppo_batch_builder():
    cfg = make_config(max_steps=2)
    model = make_model(cfg)
    ep = collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent(),
                         teacher=make_teacher(), role="flow")
    with pytest.raises(RPBatchError, match="ROLE_REJECTED"):
        build_batch([ep], config=cfg.ppo, batch_id="flow")
