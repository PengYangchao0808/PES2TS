"""RP-RL episode collection (V7.0): policy -> shield -> RelaxBackend -> records.

``collect_episode`` runs one fixed-core episode with *frozen* weights: the
policy version and the trainable state hash are captured at the start and
re-asserted at the end.  A sampled action is checked by a shield callable
(the minimal legality check here is swapped for ``rp_shield`` when it
lands); a rejected action never reaches the backend.  Legal actions are
turned into a ``pes2ts_rp_relax_request_v1`` via the frozen contract
builder, submitted to the ``RelaxBackend`` and validated as
``pes2ts_rp_relax_evidence_v1``.  ``W`` (concurrency) is a backend property;
the batch ``B`` is assembled by the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Final

import numpy as np
import torch

from pes2ts_core.contracts.rp_actions import (
    MAX_COMPONENT_A,
    SHIELD_OK,
    SHIELD_REJECT_MASK_MISMATCH,
    SHIELD_REJECT_NONFINITE,
    SHIELD_REJECT_OFF_CORE,
    SHIELD_REJECT_OVER_CAP,
    RPActionV1,
    RPBudget,
    RPPhysicalStateV1,
    ShieldDecision,
    gaussian_log_prob,
)
from pes2ts_core.contracts.rp_records import (
    RPEpisodeRecordV1,
    RPTeacherRecordV1,
    RPTransitionRecordV1,
)
from pes2ts_core.contracts.rp_relax import (
    RelaxBackend,
    RPPhysicsConfigV1,
    build_relax_request,
    check_backend,
    validate_relax_evidence_v1,
)
from pes2ts_v5.data.forward_view_build import IntentRecord
from pes2ts_v5.data.rp_views import RPActorView, RPCriticView, build_actor_view, build_critic_view
from pes2ts_v5.models.dual_decoder.coarse_encoder import state_dict_sha256
from pes2ts_v5.models.rp_rl.model import RPActorCritic

HARD_ABORT_STATUSES: Final[tuple[str, ...]] = ("CONSTRAINT_FAIL", "GEOMETRY_FAIL", "PARSER_FAIL", "LAUNCH_FAIL")
USABLE_STATUSES: Final[tuple[str, ...]] = ("CONVERGED", "MAXITER_SOFT")
COST_FIELD_PRESENT: Final[bool] = "cost_source" in {f.name for f in fields(RPTransitionRecordV1)}

ShieldCallable = Callable[[RPPhysicalStateV1, np.ndarray], ShieldDecision]
TeacherCallable = Callable[[list[RPTransitionRecordV1], RPPhysicalStateV1], RPTeacherRecordV1 | None]


class RPRolloutError(RuntimeError):
    """Typed rollout failure (``code`` / ``detail``)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)
        self.detail = str(detail)


def minimal_legality_check(state: RPPhysicalStateV1, action: np.ndarray,
                           *, max_component_a: float = MAX_COMPONENT_A) -> ShieldDecision:
    """Swap-in placeholder for ``rp_shield``: cap / finite / off-core only."""
    mask = state.mask
    action = np.asarray(action)
    if action.shape != (state.n_atoms, 3):
        return ShieldDecision(False, SHIELD_REJECT_MASK_MISMATCH, None, f"shape {action.shape}")
    if not bool(np.all(np.isfinite(action))):
        return ShieldDecision(False, SHIELD_REJECT_NONFINITE, None, "non-finite sample")
    if bool(np.any(action[~mask] != 0.0)):
        return ShieldDecision(False, SHIELD_REJECT_OFF_CORE, None, "non-core component non-zero")
    if bool(np.any(np.abs(action[mask]) > max_component_a)):
        return ShieldDecision(False, SHIELD_REJECT_OVER_CAP, None, "component over cap")
    return ShieldDecision(True, SHIELD_OK, action.astype(np.float32))


def kabsch_align(mobile: np.ndarray, reference: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Rigidly align ``mobile`` onto ``reference`` using ``weights`` rows (scoring only)."""
    w = np.asarray(weights, dtype=np.float64)[:, None]
    cw, cr = (mobile * w).sum(0) / w.sum(), (reference * w).sum(0) / w.sum()
    h = (mobile - cw).T @ ((reference - cr) * w)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (mobile - cw) @ rot.T + cr


@dataclass
class RPEpisode:
    """Collected episode: records + the per-step views PPO re-evaluates."""

    episode_id: str
    reaction_id: str
    role: str                      # "ppo" | "flow" | "eval"
    policy_version: str
    physics_version: str
    transitions: list[RPTransitionRecordV1]
    teacher_records: list[RPTeacherRecordV1 | None]
    actor_views: list[RPActorView]
    critic_views: list[RPCriticView]
    values: list[float]
    log_probs: list[float]
    record: RPEpisodeRecordV1
    reward_spec_sha256: str
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.transitions)


def _usable(evidence: Mapping[str, object], issues: list[str]) -> str:
    status = str(evidence["status"])
    if status in USABLE_STATUSES and issues:
        return "CONSTRAINT_FAIL" if any("constraint" in i or "frozen" in i for i in issues) else "PARSER_FAIL"
    if status == "LAUNCH_FAIL" and issues:
        return issues[0] if issues[0] in HARD_ABORT_STATUSES else "PARSER_FAIL"
    return status


def _make_action(state: RPPhysicalStateV1, policy, decision: ShieldDecision) -> tuple[RPActionV1, float | None]:
    sample = policy.sample.detach().cpu().numpy().astype(np.float32)
    mean = policy.mean.detach().cpu().numpy().astype(np.float32)
    std = policy.std.detach().cpu().numpy().astype(np.float32)
    logp = float(policy.log_prob.item()) if bool(torch.isfinite(policy.log_prob)) else None
    executed = None if decision.action_executed is None else np.asarray(decision.action_executed, dtype=np.float32)
    action = RPActionV1(action_sampled=sample, action_mean_old=mean, action_std_old=std, old_log_prob=logp,
                        action_executed=executed, shield_intervened=not decision.legal,
                        shield_code=decision.shield_code, active_mask=state.active_mask,
                        action_space_sha256=state.action_space().action_space_sha256)
    return action, logp


def collect_episode(model: RPActorCritic, state0: RPPhysicalStateV1, backend: RelaxBackend, *,
                    config, intent: IntentRecord, teacher: TeacherCallable | None = None,
                    shield: ShieldCallable | None = None, seed: int | None = None, role: str = "ppo",
                    start_state: RPPhysicalStateV1 | None = None) -> RPEpisode:
    """Run one episode with frozen weights; returns transitions + episode record."""
    if role not in ("ppo", "flow", "eval"):
        raise RPRolloutError("ROLE_INVALID", f"role {role!r} must be ppo|flow|eval")
    shield = shield or minimal_legality_check
    physics: RPPhysicsConfigV1 = config.physics.to_core()
    rollout = config.rollout
    policy_version = model.policy_version
    trainable_sha = state_dict_sha256({k: v.detach() for k, v in model.named_parameters() if v.requires_grad})
    gen = None if seed is None else torch.Generator().manual_seed(int(seed))
    cost_source = {"fake": "fake", "real": "local_orca"}.get(getattr(backend, "kind", ""), "unattempted")
    allow_fake = getattr(backend, "kind", None) == "fake"
    state = state0 if start_state is None else start_state
    episode = RPEpisode(state.episode_id, state.reaction_id, role, policy_version, physics.physics_version,
                        [], [], [], [], [], [], None, config.reward.spec_sha256, seed=seed or 0)  # type: ignore[arg-type]
    e_ref: float | None = None
    prev_delta: np.ndarray | None = None
    process_pred: torch.Tensor | None = None
    parent_sha: str | None = None
    stagnant, e_calls, g_calls, cpu_s, wall_s, rejected = 0, 0, 0, 0.0, 0.0, 0
    reason, truncated, censored = None, False, None
    with torch.no_grad():
        while True:
            view = build_actor_view(state=state, intent=intent, process_pred=process_pred,
                                    previous_delta_eff=prev_delta)
            policy = model.act(view, generator=gen)
            decision = shield(state, policy.sample.cpu().numpy())
            action, logp = _make_action(state, policy, decision)
            xyz_relaxed = delta_eff = None
            energy = grad = status = None
            ev_ref = req_ref = None
            n_att, retry, cpu, wall = 1, 0, None, None
            cost_missing = None
            if action.action_executed is None:
                status, cost_missing, rejected = "ACTION_ILLEGAL", "action_rejected_no_backend_call", rejected + 1
            else:
                current = action
                for attempt in range(1, physics.max_attempts + 1):
                    request = build_relax_request(state, current, physics, attempt_id=attempt,
                                                  parent_ref={"parent_record_sha256": parent_sha})
                    check_backend(request, backend, allow_fake=allow_fake)
                    outcome = backend.submit(request)
                    issues = validate_relax_evidence_v1(outcome.evidence, request=request,
                                                        constraint_epsilon_a=physics.constraint_epsilon_a)
                    status = _usable(outcome.evidence, issues)
                    ev_ref, req_ref = outcome.evidence_sha256, str(request["request_sha256"])
                    n_att, cpu, wall = attempt, outcome.evidence["cpu_seconds"], outcome.evidence["wall_seconds"]
                    e_calls += int(outcome.evidence["n_energy_eval"] or 0)
                    g_calls += int(outcome.evidence["n_gradient_eval"] or 0)
                    if status != "SCF_FAIL" or attempt >= physics.max_attempts:
                        break
                    retry += 1
                    halved = current.action_sampled * 0.5
                    current = RPActionV1(
                        action_sampled=halved, action_mean_old=current.action_mean_old,
                        action_std_old=current.action_std_old,
                        old_log_prob=gaussian_log_prob(halved, current.action_mean_old, current.action_std_old,
                                                       state.action_space().component_mask),
                        action_executed=halved, shield_intervened=False, shield_code=SHIELD_OK,
                        active_mask=state.active_mask, action_space_sha256=current.action_space_sha256)
                if status in USABLE_STATUSES:
                    xyz_relaxed = np.asarray(outcome.evidence["xyz"], dtype=np.float64)
                    delta_eff = kabsch_align(xyz_relaxed, state.xyz, ~state.mask) - state.xyz
                    energy = outcome.evidence["energy"]
                    grad = outcome.evidence["gradient"]
                    process_pred = model.process_pred(model.reference(view))
                elif status == "TIMEOUT":
                    truncated, reason, censored = True, "EXTERNAL_TRUNCATION", "censored_timeout"
                    cost_missing = "timeout_without_cost"
                elif status in HARD_ABORT_STATUSES:
                    reason = "PHYSICAL_ABORT"
            cpu, wall = (None, None) if status == "ACTION_ILLEGAL" else (cpu, wall)
            if energy is not None and e_ref is None:
                e_ref = float(energy)
            e_rel = None if (energy is None or e_ref is None) else float(energy) - e_ref
            cpu_s += float(cpu or 0.0)
            wall_s += float(wall or 0.0)
            budget = state.budget_remaining
            remaining = None if budget is None else RPBudget(
                steps=max(1, budget.steps - 1), gradient_calls=max(1, budget.gradient_calls - int(g_calls > 0)),
                cpu_seconds=max(1e-6, budget.cpu_seconds - float(cpu or 0.0)),
                wall_seconds=max(1e-6, budget.wall_seconds - float(wall or 0.0)))
            teacher_record = None if teacher is None else teacher(list(episode.transitions), state)
            d_t = getattr(teacher_record, "d_t", None)
            critic_view = build_critic_view(
                view, causal_progress=0.0 if teacher_record is None else teacher_record.causal_progress,
                d_t=0.0 if d_t is None else float(d_t), d_t_valid=d_t is not None)
            value = float(model.value(critic_view).item())
            steps_used = state.step_id + 1 - state0.step_id
            if reason is None and remaining is not None and remaining.wall_seconds <= 1e-6 + 1e-6:
                truncated, reason, censored = True, "BUDGET_STOP", "censored_budget"
            if reason is None and steps_used >= min(rollout.max_steps, rollout.budget.steps):
                reason = "BUDGET_STOP"
            if delta_eff is not None:
                stagnant = stagnant + 1 if float(np.linalg.norm(delta_eff)) < config.reward.stagnation_threshold else 0
            if reason is None and stagnant >= config.reward.stagnation_patience:
                reason = "STAGNATION_STOP"
            terminated = reason is not None and not truncated
            common = dict(reaction_id=state.reaction_id, episode_id=state.episode_id, step_id=state.step_id,
                          policy_version=policy_version, physics_version=physics.physics_version,
                          parent_record_sha256=parent_sha, atomic_numbers=state.atomic_numbers,
                          active_mask=state.active_mask, xyz_before=state.xyz.copy(),
                          action_sampled=action.action_sampled, action_executed=action.action_executed,
                          xyz_proposed=state.xyz + (action.action_executed if action.action_executed is not None
                                                    else np.zeros_like(state.xyz)),
                          xyz_relaxed_raw=xyz_relaxed, xyz_relaxed_aligned=None if delta_eff is None
                          else state.xyz + delta_eff, delta_xyz_effective=delta_eff,
                          action_mean_old=action.action_mean_old, action_std_old=action.action_std_old,
                          old_log_prob=logp, shield_intervened=action.shield_intervened,
                          shield_code=action.shield_code, step_status=str(status), orca_status=str(status),
                          request_ref=req_ref, evidence_ref=ev_ref, energy_absolute=energy,
                          energy_relative=e_rel,
                          gradient_raw=None if grad is None else np.asarray(grad), process_pred=process_pred,
                          n_attempts=n_att, n_gradient_eval=None if status == "ACTION_ILLEGAL" else int(
                              (outcome.evidence["n_gradient_eval"] or 0)),
                          retry_count=retry, cpu_seconds=cpu, wall_seconds=wall, terminated=terminated,
                          truncated=truncated, termination_reason=reason, censored_reason=censored,
                          teacher_record_ref=None if teacher_record is None else teacher_record.record_sha256(),
                          reward_spec_sha256=config.reward.spec_sha256,
                          reward_total=None if teacher_record is None else teacher_record.reward_total,
                          cost_missing_reason=cost_missing)
            if COST_FIELD_PRESENT:
                common["cost_source"] = "unattempted" if status == "ACTION_ILLEGAL" else cost_source
            record = RPTransitionRecordV1(**common)  # type: ignore[arg-type]
            episode.transitions.append(record)
            episode.teacher_records.append(teacher_record)
            episode.actor_views.append(view)
            episode.critic_views.append(critic_view)
            episode.values.append(value)
            episode.log_probs.append(logp if logp is not None else float("nan"))
            parent_sha = record.record_sha256()
            if reason is not None:
                break
            new_xyz = state.xyz if xyz_relaxed is None else xyz_relaxed
            prev_delta = delta_eff
            quality = status if status in ("CONVERGED", "MAXITER_SOFT") else "UNOBSERVED"
            state = RPPhysicalStateV1(
                reaction_id=state.reaction_id, episode_id=state.episode_id, step_id=state.step_id + 1,
                atomic_numbers=state.atomic_numbers, xyz=new_xyz, charge=state.charge,
                multiplicity=state.multiplicity, reaction_graph_ref=state.reaction_graph_ref,
                active_mask=state.active_mask, energy_absolute=energy,
                energy_relative=e_rel,
                gradient=None if grad is None else np.asarray(grad), previous_delta_eff=prev_delta,
                budget_remaining=remaining, physics_quality=quality, physics_version=physics.physics_version,
                policy_version=policy_version)
    _assert_frozen(model, policy_version, trainable_sha)
    complete = cpu_s > 0.0 or all(t.cost_missing_reason for t in episode.transitions)
    episode.record = RPEpisodeRecordV1(
        reaction_id=state.reaction_id, cohort_id="", role=role, episode_id=state0.episode_id, seed=seed or 0,
        policy_version=policy_version, physics_version=physics.physics_version,
        reward_spec_sha256=config.reward.spec_sha256, termination_reason=str(reason or "BUDGET_STOP"),
        total_steps=len(episode.transitions), total_energy_calls=e_calls, total_gradient_calls=g_calls,
        total_cpu_seconds=cpu_s if complete else None, total_wall_seconds=wall_s if complete else None,
        candidate_frames={"rejected_actions": rejected}, cost_complete=complete, censored_reason=censored)
    return episode


def _assert_frozen(model: RPActorCritic, policy_version: str, trainable_sha: str) -> None:
    if model.policy_version != policy_version:
        raise RPRolloutError("POLICY_CHANGED_DURING_EPISODE", f"{policy_version} -> {model.policy_version}")
    now = state_dict_sha256({k: v.detach() for k, v in model.named_parameters() if v.requires_grad})
    if now != trainable_sha:
        raise RPRolloutError("PARAMS_CHANGED_DURING_EPISODE", "trainable state hash changed while collecting")


class FakeTeacher:
    """Deterministic harmonic teacher for the fake backend (tests/smoke only)."""

    teacher_version: Final[str] = "fake_teacher_v1"
    alignment_version: Final[str] = "fake_align_v1"

    def __init__(self, target_xyz: np.ndarray, *, cap: float = MAX_COMPONENT_A) -> None:
        self.target = np.asarray(target_xyz, dtype=np.float64)
        self.cap = float(cap)
        self.calls = 0

    def __call__(self, prefix: list[RPTransitionRecordV1], state: RPPhysicalStateV1) -> RPTeacherRecordV1:
        self.calls += 1
        mask = state.mask
        displacement = (self.target - state.xyz) * mask[:, None]
        target = np.clip(displacement, -self.cap, self.cap) * mask[:, None]
        progress = 1.0 - float(np.linalg.norm(displacement)) / max(1e-9, float(np.linalg.norm(self.target - state.xyz)))
        last = prefix[-1] if prefix else None
        executed = None if last is None or last.action_executed is None else last.action_executed
        if executed is None:
            direction, flow, failure, progress_delta = 0.0, 0.0, 1.0, 0.0
        else:
            cos = float(np.sum(executed * target) / (np.linalg.norm(executed) * np.linalg.norm(target) + 1e-12))
            direction, flow, failure = cos, float(np.linalg.norm(executed - target)), 0.0
            progress_delta = float(np.linalg.norm(target) - np.linalg.norm(self.target - state.xyz - executed))
        reward = direction + progress_delta - 0.01 - failure
        return RPTeacherRecordV1(
            reference_irc_id="IRC_FAKE", reference_arc_length=1.0, causal_progress=progress,
            causal_progress_signed=progress, global_aligned_progress=None, target_displacement=displacement,
            target_active_action=target, direction_score=direction, flow_error=flow, spectator_error=0.0,
            reward_direction=direction, reward_progress=progress_delta, reward_cost=-0.01,
            reward_failure=-failure, reward_total=reward, terminal_reward=None, teacher_version=self.teacher_version,
            alignment_version=self.alignment_version, reference_access_log_ref=None)


__all__ = [
    "FakeTeacher", "RPEpisode", "RPRolloutError", "collect_episode", "kabsch_align", "minimal_legality_check",
]
