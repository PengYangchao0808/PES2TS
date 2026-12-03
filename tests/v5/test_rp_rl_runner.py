"""rl_runner: fake-backend smoke, exact 5+5 vs 10 resume equivalence, run store, eval."""

from __future__ import annotations

import json

import pytest
import torch

from pes2ts_v5.data.rp_records import RPRunStore
from pes2ts_v5.training.rl_runner import (
    build_backend,
    build_model,
    run_rp_eval,
    run_rp_smoke,
    run_rp_train,
)
from tests.v5.rp_testkit import (
    intent,
    make_backend,
    make_config,
    make_model,
    make_state,
    make_teacher,
)


def _stepper(model, cfg):
    opt = torch.optim.SGD(model.parameter_groups(cfg.ppo.actor_lr, cfg.ppo.critic_lr), lr=1.0)
    state = {"steps": 0}

    def backward_step(loss: torch.Tensor) -> None:
        opt.zero_grad()
        loss.backward()
        model.assert_frozen_gradients_clean()
        opt.step()
        state["steps"] += 1
    backward_step.optimizer = opt
    backward_step.state = state
    return backward_step


def _run(cfg, model, step, *, iterations, resume=None, outputs_root=None, checkpoint_dir=None):
    return run_rp_train(cfg, model=model, backend=make_backend(), states0=[make_state()],
                        intents={"RXN_T1": intent()}, backward_step=step, teacher=make_teacher(),
                        iterations=iterations, resume_from=resume,
                        optimizer_state=step.optimizer.state_dict,
                        load_optimizer_state=step.optimizer.load_state_dict,
                        checkpoint_dir=checkpoint_dir, run_store=None if outputs_root is None
                        else RPRunStore(outputs_root, run_id=cfg.run_id))


def _params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def test_ten_iteration_fake_smoke_with_run_store_and_checkpoints(tmp_path):
    cfg = make_config(max_steps=3, batch=2, iterations=10, run_id="smoke", max_kl=1e9)
    torch.manual_seed(123)
    model = make_model(cfg)
    before = model.policy_version
    step = _stepper(model, cfg)
    summary = _run(cfg, model, step, iterations=10, outputs_root=tmp_path / "runs", checkpoint_dir=tmp_path / "ck")
    assert summary["iterations"] == 10 and len(summary["history"]) == 10
    assert len(summary["consumed_batch_ids"]) == 10 and model.policy_version != before
    assert step.state["steps"] == 10 * 1 * 4                                   # 6 valid steps -> 1 minibatch, 4 epochs
    for entry in summary["history"]:
        assert entry["ppo"]["completed"] and entry["ppo"]["batch_consumed"]
        assert entry["ppo"]["n_steps"] == 1 * 4 and entry["episodes"][0]["steps"] == 3
    assert (tmp_path / "ck" / "iter00000.pt").is_file() and (tmp_path / "ck" / "iter00009.pt").is_file()
    idx = RPRunStore(tmp_path / "runs", run_id="smoke", create=False).resume_index()
    assert idx["trajectories"]["count"] == 60 and idx["episodes"]["count"] == 20
    manifest = json.loads((tmp_path / "runs" / "smoke" / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["batch_B"] == 2 and manifest["workers_W"] == 1 and manifest["backend_kind"] == "fake"
    assert manifest["reward_sha256"] == cfg.reward.spec_sha256 and "code_commit" in manifest
    assert (tmp_path / "runs" / "smoke" / "resume_index.json").is_file()


def test_exact_resume_5_plus_5_equals_10(tmp_path):
    cfg = make_config(max_steps=2, batch=2, iterations=10, run_id="eq", seed=5)
    torch.manual_seed(77)
    full_model = build_model(cfg)
    full = _run(cfg, full_model, _stepper(full_model, cfg), iterations=10)
    torch.manual_seed(77)
    half_model = build_model(cfg)
    half_step = _stepper(half_model, cfg)
    first = _run(cfg, half_model, half_step, iterations=5, checkpoint_dir=tmp_path / "ck")
    torch.manual_seed(1)                                                        # different start: must not matter
    resumed_model = build_model(cfg)
    resumed_step = _stepper(resumed_model, cfg)
    second = _run(cfg, resumed_model, resumed_step, iterations=10,
                  resume=tmp_path / "ck" / "iter00004.pt")
    assert first["iterations"] == 5 and second["iterations"] == 10
    a, b, c = _params(full_model), _params(half_model), _params(resumed_model)
    assert all(torch.equal(a[n], c[n]) for n in a), "5+5 resumed params != 10 straight params"
    assert any(not torch.equal(a[n], b[n]) for n in a)                          # the first half really differs
    assert second["consumed_batch_ids"] == full["consumed_batch_ids"]
    assert [h["indices"] for h in second["history"][2]["ppo"]["history"]] == \
        [h["indices"] for h in full["history"][7]["ppo"]["history"]]
    assert second["history"] == full["history"][5:]                              # identical records / stats


def test_eval_and_public_helpers(tmp_path):
    cfg = make_config(max_steps=2, batch=3, iterations=1, run_id="eval")
    model = build_model(cfg)
    out = run_rp_eval(cfg, model=model, backend=make_backend(), states0=[make_state()],
                      intents={"RXN_T1": intent()}, teacher=make_teacher(),
                      run_store=RPRunStore(tmp_path, run_id="eval"))
    assert out["n_episodes"] == 3 and out["termination_reasons"] == {"BUDGET_STOP": 3}
    assert out["role"] == "eval" and out["policy_version"] == model.policy_version
    assert RPRunStore(tmp_path, run_id="eval", create=False).resume_index()["episodes"]["count"] == 3
    assert build_backend(cfg, make_backend()) is not None
    with pytest.raises(Exception, match="BACKEND_REQUIRED"):
        build_backend(cfg)
    smoke = run_rp_smoke(make_config(max_steps=2, iterations=2, run_id="smk"), states0=[make_state()],
                         intents={"RXN_T1": intent()}, backend=make_backend(), backward_step=None,
                         iterations=2, outputs_root=tmp_path / "smoke")
    assert smoke["iterations"] == 2 and len(smoke["history"]) == 2
    assert RPRunStore(tmp_path / "smoke", run_id="smk", create=False).resume_index()["episodes"]["count"] == 2
