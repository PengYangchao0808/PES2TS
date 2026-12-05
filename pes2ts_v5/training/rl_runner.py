"""RP-RL run assembly (V7.0): ``run_rp_train`` / ``run_rp_eval`` / ``run_rp_smoke``.

Pure assembly — no optimizer and no backward here.  The Integrator wires a
``backward_step(loss)`` callable (``V5Trainer._backward`` + ``_optimizer_step``)
and optional optimizer-state passthroughs; the runner drives

    collect B episodes at a fixed policy version -> teacher -> GAE batch
    -> ``PPOUpdatePlan`` steps -> ``backward_step`` -> (flow round) -> checkpoint,

records everything through :class:`RPRunStore` and checkpoints / resumes
exactly (model, optimizer state passthrough, python/numpy/torch RNG,
iteration, consumed batch ids, policy version).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pes2ts_core.contracts.core import TypedContractError
from pes2ts_core.contracts.rp_actions import RPPhysicalStateV1
from pes2ts_core.contracts.rp_relax import RelaxBackend
from pes2ts_v5.data.forward_view_build import IntentRecord
from pes2ts_v5.data.rp_batch import build_batch
from pes2ts_v5.data.rp_records import RPRunStore
from pes2ts_v5.data.rp_rollout import FakeTeacher, RPEpisode, TeacherCallable, collect_episode
from pes2ts_v5.models.rp_rl.actor import DummyReferenceMove, FrozenReferenceMove
from pes2ts_v5.models.rp_rl.model import RPActorCritic
from pes2ts_v5.training.flow_adaptation import flow_adapt_round
from pes2ts_v5.training.ppo import PPOUpdatePlan

BackwardStep = Callable[[torch.Tensor], None]
#: Episode collector: `collect(model, backend, config, states0, intents, teacher, *, role, iteration, n)`.
Collector = Callable[..., list[RPEpisode]]


class RPRunnerError(TypedContractError, RuntimeError):
    """Typed runner failure (``code`` / ``detail``)."""


# ---------------------------------------------------------------------------
# construction helpers
# ---------------------------------------------------------------------------


def build_model(config, *, torch_threads: int | None = 1) -> RPActorCritic:
    """Build the actor-critic from ``config`` (frozen references loaded strictly)."""
    if torch_threads:
        torch.set_num_threads(int(torch_threads))
    ref = config.reference
    torch.manual_seed(int(config.seed))
    if ref.kind == "dummy":
        reference = DummyReferenceMove(seed=int(ref.seed))
    else:
        reference = FrozenReferenceMove.load(move_checkpoint=ref.move_checkpoint, qc_schema=ref.qc_schema,
                                             seed=int(ref.seed), expected_sha256=ref.move_sha256)
    process = None
    if ref.process_checkpoint is not None and ref.kind != "dummy":
        from pes2ts_v5.models.dual_decoder.coarse_encoder import state_dict_sha256
        from pes2ts_v5.models.dual_decoder.model import load_dual_decoder_from_checkpoint

        process = load_dual_decoder_from_checkpoint(ref.process_checkpoint, seed=int(ref.seed),
                                                    active_track="process", qc_schema=ref.qc_schema)
        if ref.process_sha256 and state_dict_sha256(process.state_dict()) != ref.process_sha256:
            raise RPRunnerError("REFERENCE_SHA", "process checkpoint sha mismatch")
    return RPActorCritic.build(reference_move=reference, process_reference=process,
                               actor_config=config.actor, critic_config=config.critic)


def build_backend(config, backend: RelaxBackend | None = None) -> RelaxBackend:
    if backend is not None:
        return backend
    if config.backend_kind == "fake":
        raise RPRunnerError("BACKEND_REQUIRED", "a fake run must inject its FakeRelaxBackend (needs a target)")
    from pes2ts_core.integration.local_orca import LocalOrcaRelaxBackend  # type: ignore[attr-defined]

    return LocalOrcaRelaxBackend()


def rng_state() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].to(torch.uint8) if torch.is_tensor(state["torch"])
                        else torch.tensor(state["torch"], dtype=torch.uint8))


@dataclass
class RPRunState:
    iteration: int = 0
    consumed_batch_ids: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# loops
# ---------------------------------------------------------------------------


def _collect(model: RPActorCritic, backend: RelaxBackend, config, states0: list[RPPhysicalStateV1],
             intents: dict[str, IntentRecord], teacher: TeacherCallable | None, *, role: str,
             iteration: int, n: int, anchor=None) -> list[RPEpisode]:
    def one(b: int) -> RPEpisode:
        st = states0[(iteration * n + b) % len(states0)]
        return collect_episode(model, st, backend, config=config, intent=intents[st.reaction_id],
                               teacher=teacher, role=role, seed=int(config.rollout.seed) * 1_000_003 + b,
                               anchor=anchor)
    return [one(b) for b in range(n)]


def _param_snapshot(module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in module.named_parameters() if p.requires_grad}


def _episode_summary(e: RPEpisode) -> dict[str, Any]:
    """Compact per-episode record of one training batch (rewards, progress, physics cost)."""
    last = e.teacher_records[-1] if e.teacher_records else None
    return {"episode_id": e.episode_id, "steps": e.length, "termination_reason": e.record.termination_reason,
            "total_reward": float(sum(t.reward_total or 0.0 for t in e.transitions)),
            "progress_last": None if last is None else float(last.causal_progress_signed),
            "orca_calls": int(sum(t.n_gradient_eval or 0 for t in e.transitions)),
            "soft_steps": int(e.record.candidate_frames.get("maxiter_soft_steps", 0))}


def _param_delta(before: dict[str, torch.Tensor], module) -> float:
    """max |theta_after - theta_before| over the trainable parameters of ``module``."""
    now = {n: p.detach() for n, p in module.named_parameters()}
    return max((float((now[n] - t).abs().max()) for n, t in before.items()), default=0.0)


def run_rp_train(config, *, model: RPActorCritic, backend: RelaxBackend, states0: list[RPPhysicalStateV1],
                 intents: dict[str, IntentRecord], backward_step: BackwardStep,
                 teacher: TeacherCallable | None = None, run_store: RPRunStore | None = None,
                 optimizer_state: Callable[[], dict] | None = None,
                 load_optimizer_state: Callable[[dict], None] | None = None,
                 resume_from: str | Path | None = None, checkpoint_dir: str | Path | None = None,
                 flow_episodes: list[RPEpisode] | None = None,
                 iterations: int | None = None, collector: Collector | None = None,
                 step_metrics: Callable[[], dict[str, float] | None] | None = None,
                 abort_on_actor_stall: int = 0, manifest_extra: dict[str, Any] | None = None,
                 anchor=None) -> dict[str, Any]:
    """PPO loop over ``iterations``; returns a run summary (exact-resume safe).

    First-class update monitors are written to ``history[i]["update"]``:
    ``actor_param_delta`` / ``actor_grad_norm_*`` / ``policy_version`` before and
    after the update.  ``abort_on_actor_stall > 0`` stops the run (summary key
    ``abort_reason = "ACTOR_STALL"``) after that many consecutive iterations in
    which the actor parameters did not move.  ``config.ppo.max_joint_kl`` is the
    second KL guard: a minibatch whose pre-update ``approx_kl`` against the
    collection policy already exceeds it is NOT applied (the step is rolled
    back by skipping it; counted in ``update.skipped_joint_kl``).
    """
    n_iter = int(iterations or config.resource.iterations)
    bsz = int(config.rollout.episodes_per_batch)
    store = run_store or RPRunStore(config.outputs_root, run_id=config.run_id)
    state = RPRunState()
    store.write_manifest({"config_sha256": config.config_hash, "policy_sha256": model.policy_version,
                          "physics_sha256": config.physics.physics_version,
                          "reward_sha256": config.reward.spec_sha256, "backend_kind": config.backend_kind,
                          "backend": getattr(backend, "name", type(backend).__name__),
                          "workers_W": int(config.rollout.orca_workers), "batch_B": bsz,
                          "capability": model.capability_map(), **dict(manifest_extra or {})})
    if resume_from is not None:
        extra = model.load_checkpoint(resume_from)
        state = RPRunState(int(extra["iteration"]), list(extra["consumed_batch_ids"]))
        restore_rng(extra["rng"])
        if load_optimizer_state is not None and extra.get("optimizer_state") is not None:
            load_optimizer_state(extra["optimizer_state"])
    collect = collector or _collect
    stall, abort_reason = 0, None
    while state.iteration < n_iter:
        it = state.iteration
        episodes = collect(model, backend, config, states0, intents, teacher, role="ppo", iteration=it, n=bsz,
                           anchor=anchor)
        for ep in episodes:
            store.append_episode(ep)
        batch = build_batch(episodes, config=config.ppo, batch_id=f"it{it:05d}",
                            order_seed=int(config.rollout.seed) * 1000 + it)
        actor_before, critic_before = _param_snapshot(model.actor), _param_snapshot(model.critic)
        version_before, grad_norms, skipped_joint = model.policy_version, [], 0
        plan = PPOUpdatePlan(model, batch, config.ppo)
        for step in plan:
            if step.breakdown.approx_kl > float(config.ppo.max_joint_kl):
                skipped_joint += 1          # severe drift vs the collection policy: do not apply this update
                continue
            backward_step(step.loss)
            probe = step_metrics() if step_metrics is not None else getattr(backward_step, "last_grad_norms", None)
            if isinstance(probe, dict):
                grad_norms.append(float(probe.get("actor", 0.0)))
        model.assert_frozen_gradients_clean()
        plan.assert_consumed()
        state.consumed_batch_ids.append(batch.batch_id)
        entry: dict[str, Any] = {"iteration": it, "ppo": plan.summary(),
                                 "episodes": [_episode_summary(e) for e in episodes]}
        if flow_episodes:
            loss, report = flow_adapt_round(model, flow_episodes, config=config)
            if report["n_samples"]:
                backward_step(loss)
            model.assert_frozen_gradients_clean()
            entry["flow"] = report
        entry["update"] = {
            "policy_version_before": version_before, "policy_version_after": model.policy_version,
            "actor_param_delta": _param_delta(actor_before, model.actor),
            "critic_param_delta": _param_delta(critic_before, model.critic),
            "actor_grad_norm_mean": (sum(grad_norms) / len(grad_norms)) if grad_norms else None,
            "actor_grad_norm_max": max(grad_norms) if grad_norms else None,
            "actor_zero_grad_steps": sum(1 for g in grad_norms if g == 0.0),
            "grad_probe_steps": len(grad_norms), "skipped_joint_kl": skipped_joint}
        state.history.append(entry)
        state.iteration += 1
        if checkpoint_dir is not None and it % int(config.resource.checkpoint_every) == 0:
            _checkpoint(model, Path(checkpoint_dir), state, optimizer_state, it)
        if abort_on_actor_stall:
            stall = stall + 1 if entry["update"]["actor_param_delta"] == 0.0 else 0
            if stall >= int(abort_on_actor_stall):
                abort_reason = "ACTOR_STALL"
                break
    store.write_index()
    summary = {"run_id": config.run_id, "iterations": state.iteration, "policy_version": model.policy_version,
               "consumed_batch_ids": state.consumed_batch_ids, "history": state.history}
    if abort_reason:
        summary["abort_reason"] = abort_reason
    return summary


def _checkpoint(model: RPActorCritic, directory: Path, state: RPRunState,
                optimizer_state: Callable[[], dict] | None, it: int) -> dict[str, Any]:
    """``iterNNNNN.pt`` is the state *after* completing iteration ``NNNNN`` (resume at NNNNN+1)."""
    return model.save_checkpoint(directory / f"iter{it:05d}.pt", iteration=state.iteration,
                                 consumed_batch_ids=state.consumed_batch_ids, rng=rng_state(),
                                 optimizer_state=None if optimizer_state is None else optimizer_state(),
                                 order_seed_policy="rollout.seed*1000+iteration")


def run_rp_eval(config, *, model: RPActorCritic, backend: RelaxBackend, states0: list[RPPhysicalStateV1],
                intents: dict[str, IntentRecord], teacher: TeacherCallable | None = None,
                n_episodes: int | None = None, run_store: RPRunStore | None = None,
                collector: Collector | None = None) -> dict[str, Any]:
    """Collect evaluation episodes (no update) and summarise them."""
    model.eval()
    collect = collector or _collect
    episodes = collect(model, backend, config, states0, intents, teacher, role="eval", iteration=0,
                       n=int(n_episodes or config.rollout.episodes_per_batch))
    if run_store is not None:
        for ep in episodes:
            run_store.append_episode(ep)
    reasons = {}
    for ep in episodes:
        reasons[ep.record.termination_reason] = reasons.get(ep.record.termination_reason, 0) + 1
    rewards = [float(sum(t.reward_total or 0.0 for t in ep.transitions)) for ep in episodes]
    return {"role": "eval", "policy_version": model.policy_version, "n_episodes": len(episodes),
            "termination_reasons": reasons, "mean_total_reward": float(np.mean(rewards)) if rewards else 0.0,
            "mean_steps": float(np.mean([e.length for e in episodes])) if episodes else 0.0,
            "gradient_calls": int(sum(e.record.total_gradient_calls for e in episodes))}


def run_rp_smoke(config, *, states0: list[RPPhysicalStateV1], intents: dict[str, IntentRecord],
                 backward_step: BackwardStep | None, backend: RelaxBackend | None = None,
                 iterations: int = 3, checkpoint_dir: str | Path | None = None,
                 outputs_root: str | Path | None = None) -> dict[str, Any]:
    """Fake-backend smoke: dummy reference, fake teacher, short PPO loop.

    ``backward_step=None`` runs a dry smoke (losses are evaluated, nothing is
    learned); pass a real stepper to exercise the learning path.
    """
    if config.backend_kind != "fake":
        raise RPRunnerError("SMOKE_FAKE_ONLY", "run_rp_smoke requires backend_kind='fake'")
    model = build_model(config)
    backend = build_backend(config, backend)
    teacher = FakeTeacher(getattr(backend, "target_xyz", states0[0].xyz))
    step: BackwardStep = backward_step if backward_step is not None else (lambda loss: None)
    return run_rp_train(config, model=model, backend=backend, states0=states0, intents=intents,
                        backward_step=step, teacher=teacher, iterations=iterations,
                        checkpoint_dir=checkpoint_dir,
                        run_store=RPRunStore(outputs_root or config.outputs_root, run_id=config.run_id))


__all__ = ["RPRunState", "RPRunnerError", "BackwardStep", "Collector", "build_backend", "build_model",
           "restore_rng", "rng_state", "run_rp_eval", "run_rp_smoke", "run_rp_train"]
