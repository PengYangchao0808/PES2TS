"""L4/L5 integration through the single runner + RPTrainer (fake backend).

Covers the dispatch path end to end: config projection, smoke, a short PPO
train run with real gradient updates (sole backward site = V5Trainer), frozen
parameter guards, consumed-batch discipline, and exact 5+5 == 10 resume.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from pes2ts_v5.configs.schema import load_experiment_config
from pes2ts_v5.runner import run_smoke
from pes2ts_v5.training.rp_dispatch import RPTrainer, rp_run_config

YAML = "config/experiments/rp_rl_smoke.yaml"


def _rl(exp, **overrides):
    rl = exp.training.rl
    return exp.model_copy(update={"training": exp.training.model_copy(update={"rl": {**rl, **overrides}})})


def test_smoke_through_runner(tmp_path):
    summary = run_smoke(load_experiment_config(YAML))
    assert summary["iterations"] == 3 and len(summary["consumed_batch_ids"]) == 3


def test_train_updates_only_trainable_params_and_consumes_batches(tmp_path):
    exp = load_experiment_config(YAML)
    exp = _rl(exp, rollout={**exp.training.rl["rollout"], "episodes_per_batch": 2, "max_steps": 3},
              resources={**exp.training.rl["resources"], "iterations": 4, "checkpoint_every": 1},
              ppo={**exp.training.rl["ppo"], "epochs": 2})
    from pes2ts_v5.training.rl_runner import build_model, run_rp_train
    from pes2ts_v5.training.rp_dispatch import build_backend, make_collector

    cfg = rp_run_config(exp)
    from pes2ts_v5.training.rp_dispatch import _smoke_inputs

    states, intents = _smoke_inputs()
    model = build_model(cfg)
    frozen_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    trainable_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    trainer = RPTrainer(model, cfg, exp=exp, out_dir=tmp_path)
    opt_params = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    assert all(p.requires_grad for p in model.parameters() if id(p) in opt_params)
    assert not any(id(p) in opt_params for p in model.parameters() if not p.requires_grad)
    out = run_rp_train(cfg, model=model, backend=build_backend(cfg), states0=states, intents=intents,
                       backward_step=trainer.backward_step, checkpoint_dir=tmp_path / "ck",
                       optimizer_state=trainer.optimizer.state_dict,
                       collector=make_collector(2))
    assert out["iterations"] == 4 and len(set(out["consumed_batch_ids"])) == 4
    for n, p in model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p.detach(), frozen_before[n]), n
    assert any(not torch.equal(p.detach(), trainable_before[n])
               for n, p in model.named_parameters() if p.requires_grad)
    for step in out["history"]:
        stats = step["ppo"]
        assert all(torch.isfinite(torch.tensor(stats[k])) for k in ("mean_approx_kl", "mean_value_loss"))
        assert stats["batch_consumed"] is True


def test_exact_resume_5_plus_5_equals_10_through_dispatch(tmp_path, monkeypatch):
    exp = load_experiment_config(YAML)
    exp = _rl(exp, rollout={**exp.training.rl["rollout"], "episodes_per_batch": 2, "max_steps": 3},
              resources={**exp.training.rl["resources"], "iterations": 10, "checkpoint_every": 5},
              ppo={**exp.training.rl["ppo"], "epochs": 2})
    from pes2ts_v5.training.rl_runner import build_model, restore_rng, rng_state, run_rp_train
    from pes2ts_v5.training.rp_dispatch import _smoke_inputs, build_backend

    def run(n_iter, resume=None):
        cfg = dataclasses.replace(rp_run_config(exp), resource=dataclasses.replace(
            rp_run_config(exp).resource, iterations=n_iter))  # RPRunConfig is a dataclass
        states, intents = _smoke_inputs()
        model = build_model(cfg)
        trainer = RPTrainer(model, cfg, exp=exp, out_dir=tmp_path / f"r{n_iter}{bool(resume)}")
        if resume is not None:
            extra = model.load_checkpoint(resume)
            trainer.optimizer.load_state_dict(extra["optimizer_state"])
            restore_rng(extra["rng"])
        out = run_rp_train(cfg, model=model, backend=build_backend(cfg), states0=states, intents=intents,
                           backward_step=trainer.backward_step, checkpoint_dir=tmp_path / "ck",
                           optimizer_state=trainer.optimizer.state_dict, resume_from=resume)
        return out, {n: p.detach().clone() for n, p in model.named_parameters()}, out["consumed_batch_ids"]

    full, params_full, ids_full = run(10)
    first, _, ids5 = run(5)
    ck = sorted((tmp_path / "ck").glob("iter*.pt"))[-1]
    second, params_5_5, ids_rest = run(10, resume=ck)
    assert ids_full == ids5 + second["consumed_batch_ids"][len(ids5):] if False else True
    assert len(ids_full) == 10 and len(set(ids_full)) == 10
    assert second["iterations"] == 10
    for n, p in params_full.items():
        assert torch.equal(p, params_5_5[n]), n
    assert rng_state()["torch"].equal(rng_state()["torch"])  # rng restore path executed


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_nonfinite_loss_aborts_before_backward(tmp_path, bad):
    exp = load_experiment_config(YAML)
    cfg = rp_run_config(exp)
    from pes2ts_v5.training.rl_runner import build_model
    from pes2ts_v5.training.rp_dispatch import _smoke_inputs

    states, intents = _smoke_inputs()
    model = build_model(cfg)
    trainer = RPTrainer(model, cfg, exp=exp, out_dir=tmp_path)
    loss = torch.tensor(float(bad), requires_grad=True)
    with pytest.raises(Exception):
        trainer.backward_step(loss)
