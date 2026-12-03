"""ppo_loss + PPOUpdatePlan: hand calcs, frozen signature, aborts, plan consumption."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from pes2ts_core.contracts.rp_frozen import assert_frozen_signature
from pes2ts_v5.data.rp_batch import RPBatchError, RPOnPolicyBatch, build_batch
from pes2ts_v5.data.rp_rollout import collect_episode
from pes2ts_v5.losses.rp_rl import RPLossError, ppo_loss
from pes2ts_v5.training.ppo import PPOStep, PPOUpdatePlan
from tests.v5.rp_testkit import (
    COMPONENT_MASK,
    intent,
    make_backend,
    make_config,
    make_model,
    make_state,
    make_teacher,
)

STD = 0.01


def _single(adv=1.0, old_logp=0.0, ret=1.0, flow=False):
    cm = torch.tensor(COMPONENT_MASK)[None]
    return RPOnPolicyBatch(
        batch_id="single", collection_policy_version="v", actions=torch.zeros(1, 1, 4, 3),
        old_mean=torch.zeros(1, 1, 4, 3), std=STD, old_log_prob=torch.tensor([[old_logp]]),
        anchor_log_prob=torch.tensor([[old_logp]]), old_values=torch.tensor([[0.0]]),
        rewards=torch.tensor([[ret]]), advantages=torch.tensor([[adv]]), returns=torch.tensor([[ret]]),
        mask=torch.ones(1, 1, dtype=torch.bool), component_mask=cm, terminated=torch.tensor([[True]]),
        truncated=torch.tensor([[False]]), bootstrap_values=torch.zeros(1),
        flow_targets=torch.zeros(1, 1, 4, 3), flow_mask=torch.tensor([[flow]]), episode_ids=["e"],
        views=[[None]], critic_views=[[None]])


def _policy(logp, mean=0.0, entropy=-28.6760845):
    return SimpleNamespace(log_prob=torch.tensor([[logp]]), mean=torch.full((1, 1, 4, 3), float(mean)),
                           entropy=torch.tensor([[entropy]]))


def test_frozen_signature():
    assert_frozen_signature(ppo_loss, "ppo_loss")


def test_single_sample_ratio_clip_value_and_kl_hand_calc():
    cfg = make_config(normalise_advantage=False).ppo
    b = _single(adv=1.0)
    lp = _policy(math.log(1.5))                      # ratio = 1.5 -> above 1 + clip -> clipped branch
    out = ppo_loss(b, new_policy=lp, values=torch.tensor([[0.5]]), config=cfg)
    assert out.n_valid == 1
    assert float(out.policy_loss) == pytest.approx(-min(1.5, 1.15), abs=1e-6)
    assert float(out.value_loss) == pytest.approx(0.5 * max((0.5 - 1.0) ** 2, (0.0 + 0.15 - 1.0) ** 2), abs=1e-6)
    assert out.clip_frac == 1.0 and out.ratio_max == pytest.approx(1.5, abs=1e-6)
    assert out.approx_kl == pytest.approx(-math.log(1.5), abs=1e-6)
    # KL(anchor || current) for equal std = ||m_new - m_old||^2 / (2 s^2) over active components
    out2 = ppo_loss(b, new_policy=_policy(0.0, mean=0.01), values=torch.tensor([[0.0]]), config=cfg)
    assert out2.kl_mean == pytest.approx(9 * 0.01 ** 2 / (2 * STD ** 2), abs=1e-3)
    assert float(out2.policy_loss) == pytest.approx(-1.0, abs=1e-6)   # ratio 1, advantage 1
    # flow term: Huber(mean - 0) on active comps / (K d0^2), K = 3
    b3 = _single(flow=True)
    out3 = ppo_loss(b3, new_policy=_policy(0.0, mean=0.01), values=torch.tensor([[0.0]]), config=cfg)
    expected_flow = 9 * (0.5 * 0.01 ** 2) / (3 * cfg.flow_d0 ** 2)
    assert float(out3.flow_loss) == pytest.approx(expected_flow, abs=1e-9)
    assert float(out3.loss) == pytest.approx(float(out3.policy_loss) + cfg.coef_value * float(out3.value_loss)
                                             + cfg.coef_flow * expected_flow, abs=1e-6)


def test_advantage_normalisation_handles_a_single_sample():
    cfg = make_config().ppo
    out = ppo_loss(_single(adv=5.0), new_policy=_policy(0.0), values=torch.tensor([[0.0]]), config=cfg)
    assert float(out.policy_loss) == pytest.approx(0.0, abs=1e-6)      # normalised single advantage == 0
    cfg2 = make_config(normalise_advantage=False).ppo
    out2 = ppo_loss(_single(adv=5.0), new_policy=_policy(0.0), values=torch.tensor([[0.0]]), config=cfg2)
    assert float(out2.policy_loss) == pytest.approx(-5.0, abs=1e-6)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_log_prob_or_value_aborts(bad):
    cfg = make_config().ppo
    with pytest.raises(RPLossError):
        ppo_loss(_single(), new_policy=_policy(bad), values=torch.tensor([[0.0]]), config=cfg)
    with pytest.raises(RPLossError):
        ppo_loss(_single(), new_policy=_policy(0.0), values=torch.tensor([[bad]]), config=cfg)
    with pytest.raises(RPLossError, match="RATIO_OVERFLOW"):
        ppo_loss(_single(), new_policy=_policy(1000.0), values=torch.tensor([[0.0]]), config=cfg)
    with pytest.raises(RPLossError, match="ROLE"):
        b = _single()
        b.role = "flow"
        ppo_loss(b, new_policy=_policy(0.0), values=torch.tensor([[0.0]]), config=cfg)


def _opt(model, cfg, lr):
    groups = model.parameter_groups(cfg.ppo.actor_lr, cfg.ppo.critic_lr)
    for g in groups:
        g["lr"] = lr
    return torch.optim.SGD(groups, lr=lr)


def test_plan_runs_epochs_marks_consumed_and_leaves_frozen_grads_clean():
    cfg = make_config(max_steps=3, batch=2, epochs=2, minibatch_size=2, normalise_advantage=False, max_kl=1e9)
    model = make_model(cfg)
    eps = [collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent(), teacher=make_teacher(),
                           seed=i) for i in range(2)]
    batch = build_batch(eps, config=cfg.ppo, batch_id="p0", order_seed=1)
    plan = PPOUpdatePlan(model, batch, cfg.ppo)
    assert len(plan) == cfg.ppo.epochs * math.ceil(batch.n_valid / 2)
    opt = _opt(model, cfg, 1e-3)
    steps = 0
    for step in plan:
        assert isinstance(step, PPOStep) and step.loss.requires_grad
        opt.zero_grad()
        step.loss.backward()
        model.assert_frozen_gradients_clean()
        opt.step()
        steps += 1
    assert steps == len(plan) and batch.consumed and plan.completed and not plan.stopped_early
    s = plan.summary()
    assert s["n_steps"] == steps and s["mean_approx_kl"] >= 0.0 and s["batch_consumed"]
    assert [h["epoch"] for h in s["history"]] == [0] * math.ceil(batch.n_valid / 2) + [1] * math.ceil(batch.n_valid / 2)
    with pytest.raises(RPBatchError, match="BATCH_CONSUMED"):
        batch.assert_fresh(model.policy_version)
    stale = build_batch(eps, config=cfg.ppo, batch_id="stale")
    with pytest.raises(RPBatchError, match="POLICY_VERSION_MISMATCH"):
        stale.assert_fresh(model.policy_version)


def test_plan_stops_early_on_max_kl():
    cfg = make_config(max_steps=2, batch=1, epochs=4, minibatch_size=1, max_kl=1e-9, normalise_advantage=False)
    model = make_model(cfg)
    ep = collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent(), seed=0,
                         teacher=make_teacher())
    batch = build_batch([ep], config=cfg.ppo, batch_id="p1")
    plan = PPOUpdatePlan(model, batch, cfg.ppo)
    opt = _opt(model, cfg, 1.0)
    n = 0
    for step in plan:
        opt.zero_grad()
        step.loss.backward()
        opt.step()
        n += 1
        assert n < len(plan)
    assert plan.stopped_early and not plan.completed and batch.consumed and n == 2
