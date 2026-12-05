"""L4/L5 integration through the single runner + RPTrainer (fake backend).

Covers the dispatch path end to end: config projection, smoke, a PPO train
run with real gradient updates (sole backward site = V5Trainer), frozen
parameter guards, consumed-batch discipline and 5+5 == 10 resume.

V7.0 P0 (2026-12-05) -- "runner path actor zero-update": ``minibatch_size: 1``
combined with a per-minibatch advantage normalisation zeroed EVERY advantage
(single-sample minibatch: zero centred advantage), so the policy gradient was
exactly zero, while AdamW's default weight decay kept shrinking the unused
actor layers and thereby changed ``policy_version`` every iteration.  The
tests below therefore run on a NON-degenerate buffer (fake teacher, mixed atom
counts, single-sample minibatches) and assert that the actor really moves.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from pes2ts_core.contracts.rp_actions import RPBudget, RPPhysicalStateV1
from pes2ts_core.contracts.rp_records import canonical_sha256
from pes2ts_core.utils.hashing import sha256_file
from pes2ts_v5.configs.rl import TEACHER_SUBSET_SHA256
from pes2ts_v5.configs.schema import load_experiment_config
from pes2ts_v5.data.forward_view_build import IntentRecord
from pes2ts_v5.data.rp_batch import build_batch
from pes2ts_v5.data.rp_rollout import collect_episode
from pes2ts_v5.runner import run_smoke, run_train
from pes2ts_v5.training.ppo import PPOUpdatePlan
from pes2ts_v5.training.rp_dispatch import (
    RPTrainer,
    build_backend,
    make_collector,
    rp_run_config,
)
from pes2ts_v5.training.rp_smoke import _SMOKE_MASK, _SMOKE_XYZ, _SMOKE_Z, _smoke_inputs
from pes2ts_v5.training.rl_runner import build_model, restore_rng, run_rp_train

YAML = "config/experiments/rp_rl_smoke.yaml"

_BIG_XYZ = np.array([[1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.30, 0.25, 0.0], [0.0, 1.40, 0.10],
                     [2.0, -1.0, 0.3], [-2.2, 0.8, -0.2]])
_BIG_Z = (1, 6, 1, 8, 8, 1)
_BIG_MASK = (True, True, True, False, False, False)   # same active core + two spectators


def _rl(exp, **overrides):
    rl = exp.training.rl
    return exp.model_copy(update={"training": exp.training.model_copy(update={"rl": {**rl, **overrides}})})


def _config(**overrides):
    exp = load_experiment_config(YAML)
    exp = _rl(exp, rollout={**exp.training.rl["rollout"], "episodes_per_batch": 4, "max_steps": 4},
              resources={**exp.training.rl["resources"], "iterations": 2, "checkpoint_every": 1},
              ppo={**exp.training.rl["ppo"], "epochs": 2, "minibatch_size": 1, "max_kl": 1e9, **overrides})
    return exp, rp_run_config(exp)


def _mixed_inputs(n_small: int = 2, n_big: int = 2):
    """Smoke states with two different atom counts (4 and 6) in one batch."""
    states, intents = _smoke_inputs(n_small)
    states, intents = list(states), dict(intents)
    for i in range(n_big):
        rid = f"RXN_BIG_{i:04d}"
        states.append(RPPhysicalStateV1(
            reaction_id=rid, episode_id=f"{rid}:ep0", step_id=0, atomic_numbers=_BIG_Z, xyz=_BIG_XYZ.copy(),
            charge=0, multiplicity=1, reaction_graph_ref=canonical_sha256({"edits": [[0, 1], [0, 2]], "i": 100 + i}),
            active_mask=_BIG_MASK, budget_remaining=RPBudget(48, 1200, 3600.0, 7200.0)))
        intents[rid] = dataclasses.replace(intents["RXN_SMOKE_0000"], atoms=_BIG_Z)
    return states, intents


def _snapshot(model, trainable: bool):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad is trainable}


def _fixed_buffer(model, cfg, states, intents):
    """One non-degenerate mixed-N buffer (fake teacher -> non-zero rewards)."""
    backend = build_backend(cfg)
    teacher = _fake_teacher(backend, states)
    return [collect_episode(model, st, backend, config=cfg, intent=intents[st.reaction_id], teacher=teacher,
                            role="ppo") for st in states]


def _fake_teacher(backend, states):
    from pes2ts_v5.data.rp_rollout import FakeTeacher

    return FakeTeacher(getattr(backend, "target_xyz", states[0].xyz))


def test_smoke_through_runner(tmp_path):
    summary = run_smoke(load_experiment_config(YAML))
    assert summary["iterations"] == 3 and len(summary["consumed_batch_ids"]) == 3


def test_runner_path_actor_really_updates(tmp_path, monkeypatch):
    """Phase-1 gate: end to end through ``runner.run_train`` on the P0 trigger config."""
    import pes2ts_v5.training.rp_dispatch as rd

    monkeypatch.setenv("PES2TS_RP_OUTPUTS_ROOT", str(tmp_path / "store"))   # never the repo outputs dir
    exp, cfg = _config()
    states, intents = _mixed_inputs()
    monkeypatch.setattr(rd, "_prepare", lambda exp, role="interaction_train", inputs_dir=None: (cfg, states, intents))
    summary = run_train(exp, out_dir=tmp_path)
    assert summary["iterations"] == 2 and len(set(summary["consumed_batch_ids"])) == 2
    manifest = json.loads((tmp_path / "store" / cfg.run_id / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["teacher_subset_sha256"] == TEACHER_SUBSET_SHA256 and manifest["teacher_subset_part"] == "train"
    assert manifest["normalize_reward_online"] is False and manifest["actor_stall_abort"] == 2
    assert manifest["reward_scales"]["l_ref"] == cfg.reward.l_ref and manifest["bc_anchor"] is False
    for entry in summary["history"]:
        upd, ppo = entry["update"], entry["ppo"]
        assert ppo["completed"] and ppo["batch_consumed"] and ppo["n_steps"] == 2 * 16   # 4 episodes x 4 steps, 2 epochs
        assert upd["actor_param_delta"] > 0.0, "actor did not move (V7.0 P0 regression)"
        assert upd["actor_grad_norm_mean"] > 0.0 and upd["actor_grad_norm_max"] > 0.0
        assert upd["actor_zero_grad_steps"] == 0 and upd["grad_probe_steps"] == ppo["n_steps"]
        assert upd["policy_version_after"] != upd["policy_version_before"]
        assert ppo["mean_approx_kl"] > 0.0 and ppo["ratio_std"] > 0.0 and ppo["advantage_std_raw"] > 0.0
        assert all(math.isfinite(ppo[k]) for k in ("mean_policy_loss", "mean_value_loss", "max_approx_kl",
                                                   "explained_variance", "ratio_std"))
        assert upd["critic_param_delta"] > 0.0
    ckpts = sorted((tmp_path / cfg.run_id / "checkpoints").glob("iter*.pt"))
    assert [p.name for p in ckpts] == ["iter00000.pt", "iter00001.pt"]
    frozen = {torch.load(p, map_location="cpu", weights_only=False)["frozen_sha256"] for p in ckpts}
    assert len(frozen) == 1                                                        # frozen backbone never changed
    assert torch.load(ckpts[0], map_location="cpu", weights_only=False)["frozen_sha256"] == \
        build_model(cfg).frozen_sha256


def test_critic_warmup_freezes_the_actor(tmp_path, monkeypatch):
    """Stage A: ``actor_lr = 0`` keeps the actor bit-identical while the critic learns;
    the actor-stall breaker is off during a warm-up."""
    import pes2ts_v5.training.rp_dispatch as rd

    monkeypatch.setenv("PES2TS_RP_OUTPUTS_ROOT", str(tmp_path / "store"))
    exp, cfg = _config(actor_lr=0.0)
    states, intents = _mixed_inputs()
    monkeypatch.setattr(rd, "_prepare", lambda exp, role="interaction_train", inputs_dir=None: (cfg, states, intents))
    summary = run_train(exp, out_dir=tmp_path)
    assert "abort_reason" not in summary and summary["iterations"] == 2
    for entry in summary["history"]:
        upd, ppo = entry["update"], entry["ppo"]
        assert upd["actor_param_delta"] == 0.0 and upd["policy_version_after"] == upd["policy_version_before"]
        assert upd["critic_param_delta"] > 0.0 and upd["actor_grad_norm_mean"] > 0.0    # gradient flows, lr is 0
        assert upd["skipped_joint_kl"] == 0 and ppo["completed"]


def test_policy_init_bc_anchor_and_joint_kl_guard(tmp_path, monkeypatch):
    """Stage B wiring: warm start from a checkpoint (actor+critic), BC anchor penalty
    against the initial actor, and the second KL guard that skips drifted steps."""
    import pes2ts_v5.training.rp_dispatch as rd

    monkeypatch.setenv("PES2TS_RP_OUTPUTS_ROOT", str(tmp_path / "store"))
    exp, cfg = _config(epochs=1)
    states, intents = _mixed_inputs()
    monkeypatch.setattr(rd, "_prepare", lambda exp, role="interaction_train", inputs_dir=None: (cfg, states, intents))
    run_train(exp, out_dir=tmp_path)
    ck = tmp_path / cfg.run_id / "checkpoints" / "iter00001.pt"
    loaded_version = torch.load(ck, map_location="cpu", weights_only=False)["policy_version"]

    exp2, cfg2 = _config(epochs=1, coef_bc=0.05, max_joint_kl=1e-12)
    cfg2 = dataclasses.replace(cfg2, run_id="rp-rl-init")
    extras = {**(exp2.rp_rl_extras or {}), "model": {**(exp2.rp_rl_extras or {}).get("model", {}),
                                                     "policy_init": str(ck)}}
    exp2 = exp2.model_copy(update={"rp_rl_extras": extras})
    monkeypatch.setattr(rd, "_prepare", lambda exp, role="interaction_train", inputs_dir=None: (cfg2, states, intents))
    summary = run_train(exp2, out_dir=tmp_path / "second")
    upd, ppo = summary["history"][0]["update"], summary["history"][0]["ppo"]
    assert upd["policy_version_before"] == loaded_version                       # actor warm-started from the file
    steps = ppo["history"]
    assert steps[0]["bc_loss"] == 0.0 and max(s["bc_loss"] for s in steps[1:]) > 0.0   # anchor = initial actor
    assert upd["skipped_joint_kl"] >= 1 and upd["skipped_joint_kl"] < ppo["n_steps"]
    assert upd["actor_param_delta"] > 0.0                                          # only the non-drifted steps applied
    manifest = json.loads((tmp_path / "store" / "rp-rl-init" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["init"]["actor"]["sha256"] == sha256_file(ck) and manifest["bc_anchor"] is True


def test_runner_path_matches_direct_ppo_update_on_fixed_buffer(tmp_path):
    """Same buffer, same initial weights, same optimizer state and minibatch order:
    ``RPTrainer.backward_step`` (runner) == AdamW + clip reference stepper (direct)."""
    exp, cfg = _config(epochs=2, minibatch_size=3)
    states, intents = _mixed_inputs()
    torch.manual_seed(77)
    episodes = _fixed_buffer(build_model(cfg), cfg, states, intents)
    assert len({st.n_atoms for st in states}) == 2                                  # mixed atom counts in one buffer

    def direct_step(model, opt):
        def step(loss: torch.Tensor) -> None:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
        return step

    finals = {}
    for path in ("direct", "runner"):
        torch.manual_seed(77)
        model = build_model(cfg)
        assert model.reference_move.training is False                 # frozen backbone stays in eval mode
        frozen_before = _snapshot(model, trainable=False)
        buffers_before = {n: b.clone() for n, b in model.named_buffers()}
        if path == "direct":
            opt = torch.optim.AdamW(model.parameter_groups(cfg.ppo.actor_lr, cfg.ppo.critic_lr), weight_decay=0.0)
            stepper = direct_step(model, opt)
        else:
            trainer = RPTrainer(model, cfg, exp=exp, out_dir=tmp_path / path)
            assert all(g["weight_decay"] == 0.0 for g in trainer.optimizer.param_groups)
            stepper = trainer.backward_step
        model.train()                                                    # must not un-freeze the references
        assert model.reference_move.training is False
        assert model.process_reference is None or model.process_reference.training is False
        before = _snapshot(model, trainable=True)
        for it in range(2):                                              # >= 2 PPO updates on the fixed buffer
            batch = build_batch(episodes, config=cfg.ppo, batch_id=f"it{it:05d}", order_seed=17 * 1000 + it)
            if it:   # re-label the fixed buffer as freshly collected under the current policy
                batch = dataclasses.replace(batch, batch_id=f"it{it:05d}", collection_policy_version=model.policy_version)
            plan = PPOUpdatePlan(model, batch, cfg.ppo)
            seen = []
            for step in plan:
                assert torch.isfinite(step.loss) and step.loss.grad_fn is not None
                stepper(step.loss)
                seen.append(step.breakdown.approx_kl)
            assert plan.completed and batch.consumed and len(seen) == plan.__len__()
        after = _snapshot(model, trainable=True)
        assert any(not torch.equal(before[n], after[n]) for n in before)  # something really moved
        for n, p in model.named_parameters():
            if not p.requires_grad:
                assert torch.equal(p.detach(), frozen_before[n]), n       # frozen params: exactly 0.0 change
        for n, b in model.named_buffers():
            assert torch.equal(b, buffers_before[n]), n                   # frozen buffers: exactly 0.0 change
        finals[path] = after
    for n in finals["direct"]:
        assert torch.allclose(finals["direct"][n], finals["runner"][n], rtol=1e-4, atol=1e-6), n


def test_single_sample_minibatch_keeps_the_advantage_signal():
    """P0 regression: ``minibatch_size=1`` must not zero the normalised advantage."""
    from tests.v5.rp_testkit import intent, make_backend, make_config, make_model, make_state, make_teacher

    cfg = make_config(max_steps=3, batch=2, epochs=2, minibatch_size=1, max_kl=1e9)
    torch.manual_seed(11)
    model = make_model(cfg)
    episodes = [collect_episode(model, make_state(), make_backend(), config=cfg, intent=intent(),
                                teacher=make_teacher(), role="ppo") for _ in range(2)]
    batch = build_batch(episodes, config=cfg.ppo, batch_id="p0", order_seed=3)
    mean, std = batch.advantage_statistics()
    assert std > 0.0
    single = batch.minibatch(batch.minibatch_order(0, 1)[0])
    assert single.n_valid == 1 and single.advantage_statistics() == (mean, std)   # inherited, not re-computed
    before = _snapshot(model, trainable=True)
    opt = torch.optim.AdamW(model.parameter_groups(cfg.ppo.actor_lr, cfg.ppo.critic_lr), weight_decay=0.0)
    norms = []
    plan = PPOUpdatePlan(model, batch, cfg.ppo)
    for step in plan:
        opt.zero_grad(set_to_none=True)
        step.loss.backward()
        norms.append(sum(float(p.grad.pow(2).sum()) for p in model.actor.parameters() if p.grad is not None) ** 0.5)
        opt.step()
    after = _snapshot(model, trainable=True)
    delta = max(float((after[n] - before[n]).abs().max()) for n in before if n.startswith("actor."))
    assert delta > 0.0 and min(norms) > 0.0                           # every single-sample step carries gradient
    summary = plan.summary()
    assert summary["mean_approx_kl"] > 0.0 and summary["ratio_std"] > 0.0
    assert summary["advantage_std_raw"] == std and math.isfinite(summary["explained_variance"])


def test_zero_signal_never_drifts_the_actor_and_trips_the_stall_breaker(tmp_path):
    """No reward signal (no teacher): the actor must stay bit-identical (no weight-decay
    drift, ``policy_version`` constant) and ``abort_on_actor_stall`` stops the run."""
    exp, cfg = _config()
    states, intents = _smoke_inputs(4)
    torch.manual_seed(5)
    model = build_model(cfg)
    before, version = _snapshot(model, trainable=True), model.policy_version
    trainer = RPTrainer(model, cfg, exp=exp, out_dir=tmp_path)
    out = run_rp_train(cfg, model=model, backend=build_backend(cfg), states0=states, intents=intents,
                       backward_step=trainer.backward_step, step_metrics=trainer.step_metrics, teacher=None,
                       iterations=4, abort_on_actor_stall=2)
    assert out["abort_reason"] == "ACTOR_STALL" and out["iterations"] == 2
    assert model.policy_version == version
    for n, p in model.named_parameters():
        if n.startswith("actor."):
            assert torch.equal(p.detach(), before[n]), n
    assert all(e["update"]["actor_param_delta"] == 0.0 and e["update"]["actor_grad_norm_mean"] == 0.0
               for e in out["history"])


def test_exact_resume_5_plus_5_equals_10_through_dispatch(tmp_path):
    """Resume restores RNG + optimizer + iteration state: same trajectory to float
    tolerance on a NON-vacuous run (actor and critic really learn)."""
    exp, cfg = _config(epochs=2, minibatch_size=8, actor_lr=1e-6, critic_lr=1e-5, max_kl=1e9)
    states, intents = _mixed_inputs()
    backend, teacher = build_backend(cfg), None

    def run(n_iter, resume=None, tag=""):
        nonlocal teacher
        config = dataclasses.replace(cfg, resource=dataclasses.replace(cfg.resource, iterations=n_iter))
        torch.manual_seed(77)
        model = build_model(config)
        teacher = teacher or _fake_teacher(backend, states)
        trainer = RPTrainer(model, config, exp=exp, out_dir=tmp_path / f"r{n_iter}{tag}")
        if resume is not None:
            extra = model.load_checkpoint(resume)
            trainer.optimizer.load_state_dict(extra["optimizer_state"])
            restore_rng(extra["rng"])
        out = run_rp_train(config, model=model, backend=backend, states0=states, intents=intents,
                           backward_step=trainer.backward_step, step_metrics=trainer.step_metrics,
                           teacher=teacher, checkpoint_dir=tmp_path / "ck",
                           optimizer_state=trainer.optimizer.state_dict, resume_from=resume)
        return out, {n: p.detach().clone() for n, p in model.named_parameters()}

    full, params_full = run(10)
    _, _ = run(5)
    ck = sorted((tmp_path / "ck").glob("iter*.pt"))[-1]
    second, params_5_5 = run(10, resume=ck)
    assert len(full["consumed_batch_ids"]) == 10 and second["iterations"] == 10
    assert second["consumed_batch_ids"] == full["consumed_batch_ids"]
    assert all(e["update"]["actor_param_delta"] > 0.0 for e in full["history"])      # non-vacuous: the actor learns
    for n, p in params_full.items():
        assert torch.allclose(p, params_5_5[n], rtol=1e-3, atol=1e-6), n


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_nonfinite_loss_aborts_before_backward(tmp_path, bad):
    exp = load_experiment_config(YAML)
    cfg = rp_run_config(exp)
    states, intents = _smoke_inputs()
    model = build_model(cfg)
    trainer = RPTrainer(model, cfg, exp=exp, out_dir=tmp_path)
    loss = torch.tensor(float(bad), requires_grad=True)
    with pytest.raises(Exception):
        trainer.backward_step(loss)
