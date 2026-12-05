"""rl_runner: fake-backend smoke, exact 5+5 vs 10 resume equivalence, run store, eval."""

from __future__ import annotations

import json
import math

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


@pytest.fixture(autouse=True)
def _single_thread_bitwise():
    """Pin the intra-op thread count to shrink float-order noise (the CPU kernels
    are alignment / thread-order sensitive; bitwise equality is not guaranteed
    even at one thread -- see ``_same``)."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _stepper(model, cfg, lr: float = 1.0):
    # ``lr=1.0`` saturates every update (visible smoke); the resume test uses a small
    # step so that float noise is not amplified by the update dynamics.
    opt = torch.optim.SGD(model.parameter_groups(cfg.ppo.actor_lr, cfg.ppo.critic_lr), lr=lr)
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


def _same(a, b, path: str = "history", *, rel: float = 1e-4, tol: float = 1e-5) -> None:
    """Recursive equality: exact for discrete values, float-tolerant for numbers.

    Bitwise equality is NOT guaranteed on this CPU stack (vectorized kernels
    are alignment / thread-order sensitive: 1e-13..1e-7 drift between two
    otherwise identical runs, observed 2026-12-05).  The resume contract is
    exact for RNG, optimizer state and every discrete record (batch ids,
    minibatch indices, termination reasons) and float-tight for numerics.
    """
    if path.endswith(("policy_version_before", "policy_version_after")):
        assert len(a) == len(b) == 64, path                                     # sha256: not float-comparable
    elif isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys(), f"{path}: keys differ"
        for key in a:
            _same(a[key], b[key], f"{path}.{key}", rel=rel, tol=tol)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", rel=rel, tol=tol)
    elif isinstance(a, float) and isinstance(b, float):
        assert math.isclose(a, b, rel_tol=rel, abs_tol=tol), f"{path}: {a!r} != {b!r}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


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
    full = _run(cfg, full_model, _stepper(full_model, cfg, lr=1e-5), iterations=10)
    torch.manual_seed(77)
    half_model = build_model(cfg)
    half_step = _stepper(half_model, cfg, lr=1e-5)
    first = _run(cfg, half_model, half_step, iterations=5, checkpoint_dir=tmp_path / "ck")
    torch.manual_seed(1)                                                        # different start: must not matter
    resumed_model = build_model(cfg)
    resumed_step = _stepper(resumed_model, cfg, lr=1e-5)
    second = _run(cfg, resumed_model, resumed_step, iterations=10,
                  resume=tmp_path / "ck" / "iter00004.pt")
    assert first["iterations"] == 5 and second["iterations"] == 10
    a, b, c = _params(full_model), _params(half_model), _params(resumed_model)
    for n in a:
        assert torch.allclose(a[n], c[n], rtol=1e-3, atol=1e-6), f"5+5 resumed != 10 straight: {n}"
    assert any(not torch.equal(a[n], b[n]) for n in a)                          # the first half really differs
    assert all(e["update"]["actor_param_delta"] > 0.0 for e in full["history"])  # non-vacuous: the actor learns
    assert second["consumed_batch_ids"] == full["consumed_batch_ids"]
    assert [h["indices"] for h in second["history"][2]["ppo"]["history"]] == \
        [h["indices"] for h in full["history"][7]["ppo"]["history"]]
    # Resume restores RNG + optimizer + iteration state: the same trajectory to
    # float tolerance (bitwise equality does not hold on this CPU stack).
    _same(second["history"], full["history"][5:])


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
