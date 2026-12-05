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

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
import torch

from pes2ts_core.contracts.core import TypedContractError
from pes2ts_core.contracts.rp_actions import (
    MAX_COMPONENT_A,
    SHIELD_OK,
    SHIELD_REJECT_MASK_MISMATCH,
    SHIELD_REJECT_NONFINITE,
    SHIELD_REJECT_OFF_CORE,
    SHIELD_REJECT_OVER_CAP,
    RPActionV1,
    RPPhysicalStateV1,
    ShieldDecision,
)
from pes2ts_core.contracts.rp_records import (
    RPEpisodeRecordV1,
    RPTeacherRecordV1,
    RPTransitionRecordV1,
)
from pes2ts_core.contracts.rp_relax import RelaxBackend, RPPhysicsConfigV1
from pes2ts_core.evaluation.causal_alignment import CausalAlignmentConfig
from pes2ts_core.evaluation.curve_metrics import (
    STEP_SOFT,
    TEACHER_CONFIG,
    TERM_NAMES,
    flow_error,
    spectator_error,
    step_reward,
    terminal_reward,
)
from pes2ts_core.generation.planning.rp_env_wrapper import (
    decrement_budget,
    exhausted_budget,
    next_physics_state,
)
from pes2ts_core.generation.planning.rp_environment import USABLE_STATUSES, physical_step
from pes2ts_v5.data.forward_view_build import IntentRecord
from pes2ts_v5.data.rp_views import RPActorView, RPCriticView, build_actor_view, build_critic_view
from pes2ts_v5.models.dual_decoder.coarse_encoder import state_dict_sha256
from pes2ts_v5.models.rp_rl.model import RPActorCritic

ShieldCallable = Callable[[RPPhysicalStateV1, np.ndarray], ShieldDecision]
TeacherCallable = Callable[[list[RPTransitionRecordV1], RPPhysicalStateV1], RPTeacherRecordV1 | None]


class RPRolloutError(TypedContractError, RuntimeError):
    """Typed rollout failure (``code`` / ``detail``)."""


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
    anchor_means: list = field(default_factory=list)   # BC anchor mean per step (None when no anchor)

    @property
    def length(self) -> int:
        return len(self.transitions)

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
                    start_state: RPPhysicalStateV1 | None = None, anchor=None) -> RPEpisode:
    """Run one episode with frozen weights: policy -> shield -> ``physical_step`` -> records.

    ``seed`` makes the sampled actions reproducible for that episode slot;
    ``anchor(view, model)`` (optional) returns the frozen BC-actor mean at each step.
    """
    if role not in ("ppo", "flow", "eval"):
        raise RPRolloutError("ROLE_INVALID", f"role {role!r} must be ppo|flow|eval")
    shield = shield or minimal_legality_check
    physics: RPPhysicsConfigV1 = config.physics.to_core()
    rollout = config.rollout
    policy_version = model.policy_version
    trainable_sha = state_dict_sha256({k: v.detach() for k, v in model.named_parameters() if v.requires_grad})
    gen = None if seed is None else torch.Generator().manual_seed(int(seed))
    state = state0 if start_state is None else start_state
    state = replace(state, policy_version=policy_version)   # records inherit the collection policy
    episode = RPEpisode(state.episode_id, state.reaction_id, role, policy_version, physics.physics_version,
                        [], [], [], [], [], [], None, config.reward.spec_sha256, seed=seed or 0)  # type: ignore[arg-type]
    e_ref: float | None = None
    process_pred: torch.Tensor | None = None
    parent_sha: str | None = None
    stagnant, e_calls, g_calls, cpu_s, wall_s, rejected = 0, 0, 0, 0.0, 0.0, 0
    soft_streak, soft_total = 0, 0
    with torch.no_grad():
        while True:
            view = build_actor_view(state=state, intent=intent, process_pred=process_pred,
                                    previous_delta_eff=state.previous_delta_eff)
            policy = model.act(view, generator=gen)
            decision = shield(state, policy.sample.cpu().numpy())
            action, logp = _make_action(state, policy, decision)
            rejected += int(action.action_executed is None)
            # -- the single environment implementation (Agent A, contract §5.1) -------------
            record = physical_step(state, action, backend=backend, config=physics,
                                   parent_record_sha256=parent_sha, episode_start_energy=e_ref)
            status = record.step_status
            soft_streak = soft_streak + 1 if status == STEP_SOFT else (0 if status in USABLE_STATUSES else soft_streak)
            soft_total += int(status == STEP_SOFT)
            if record.energy_absolute is not None:
                e_ref = record.energy_absolute if e_ref is None else e_ref
                record = replace(record, energy_relative=float(record.energy_absolute) - e_ref)
            if status in USABLE_STATUSES:
                process_pred = model.process_pred(model.reference(view))
                stagnant = stagnant + 1 if float(np.linalg.norm(record.delta_xyz_effective)) \
                    < config.reward.stagnation_threshold else 0
            e_calls += int(record.n_energy_eval or 0)
            g_calls += int(record.n_gradient_eval or 0)
            cpu_s += float(record.cpu_seconds or 0.0)
            wall_s += float(record.wall_seconds or 0.0)
            budget = state.budget_remaining
            remaining = None if budget is None else decrement_budget(budget, record)
            # -- teacher / critic side-channel (never an Actor input) --------------------------
            teacher_record = None if teacher is None else teacher(list(episode.transitions), state)
            d_t = getattr(teacher_record, "d_t", None)
            critic_view = build_critic_view(
                view, causal_progress=0.0 if teacher_record is None else teacher_record.causal_progress,
                d_t=0.0 if d_t is None else float(d_t), d_t_valid=d_t is not None)
            value = float(model.value(critic_view).item())
            # -- episode-level stopping on top of the physics verdict -------------------------
            reason, truncated, censored = record.termination_reason, record.truncated, record.censored_reason
            steps_used = state.step_id + 1 - state0.step_id
            if reason is None and budget is not None:
                if steps_used >= int(rollout.max_steps):        # NOT the *remaining* budget: that halved the
                    reason = "BUDGET_STOP"                       # episode (48 -> 24 steps) before Day-2 (P2 fix)
                elif remaining is None:                       # CPU / wall / gradient budget exhausted
                    reason, truncated, censored = "BUDGET_STOP", True, "censored_budget"
            if reason is None and stagnant >= config.reward.stagnation_patience:
                reason = "STAGNATION_STOP"
            if reason is None and (soft_streak >= config.reward.max_consecutive_soft
                                   or soft_total >= config.reward.max_total_soft):
                reason = "PHYSICAL_ABORT"     # light second-level breaker: unconverged frames snowball
            step_reward_value = None if teacher_record is None else float(teacher_record.reward_total)
            if step_reward_value is not None and reason == "PHYSICAL_ABORT":
                step_reward_value += terminal_reward(reason, config.reward.to_teacher_config())
            record = replace(record, terminated=reason is not None and not truncated, truncated=truncated,
                             termination_reason=reason, censored_reason=censored,
                             teacher_record_ref=None if teacher_record is None else teacher_record.record_sha256(),
                             reward_spec_sha256=config.reward.spec_sha256,
                             reward_total=step_reward_value)
            episode.transitions.append(record)
            episode.teacher_records.append(teacher_record)
            episode.actor_views.append(view)
            episode.critic_views.append(critic_view)
            episode.anchor_means.append(None if anchor is None else np.asarray(anchor(view, model)))
            episode.values.append(value)
            episode.log_probs.append(logp if logp is not None else float("nan"))
            parent_sha = record.record_sha256()
            if reason is not None:
                break
            state = next_physics_state(state, record, physics, remaining or exhausted_budget())
    _assert_frozen(model, policy_version, trainable_sha)
    complete = all(t.cost_missing_reason is not None or t.cpu_seconds is not None for t in episode.transitions)
    episode.record = RPEpisodeRecordV1(
        reaction_id=state.reaction_id, cohort_id="", role=role, episode_id=state0.episode_id, seed=seed or 0,
        policy_version=policy_version, physics_version=physics.physics_version,
        reward_spec_sha256=config.reward.spec_sha256, termination_reason=str(reason or "BUDGET_STOP"),
        total_steps=len(episode.transitions), total_energy_calls=e_calls, total_gradient_calls=g_calls,
        total_cpu_seconds=cpu_s if complete else None, total_wall_seconds=wall_s if complete else None,
        candidate_frames={"rejected_actions": rejected, "maxiter_soft_steps": soft_total},
        cost_complete=complete, censored_reason=censored)
    return episode

def _assert_frozen(model: RPActorCritic, policy_version: str, trainable_sha: str) -> None:
    if model.policy_version != policy_version:
        raise RPRolloutError("POLICY_CHANGED_DURING_EPISODE", f"{policy_version} -> {model.policy_version}")
    now = state_dict_sha256({k: v.detach() for k, v in model.named_parameters() if v.requires_grad})
    if now != trainable_sha:
        raise RPRolloutError("PARAMS_CHANGED_DURING_EPISODE", "trainable state hash changed while collecting")

class FakeTeacher:
    """Deterministic harmonic teacher for the fake backend (tests/smoke only).

    Emits the SAME reward schema v2 as the real teacher (:func:`step_reward`) with
    a straight-line "path" towards ``target_xyz`` in the active subspace; the
    signed progress increment is the relative approach of the step, capped by the
    anchor ``jump`` / ``backtrack`` limits exactly like the IRC alignment.
    """

    teacher_version: Final[str] = "fake_teacher_v2"
    alignment_version: Final[str] = "fake_align_v2"
    _ANCHOR = CausalAlignmentConfig()

    def __init__(self, target_xyz: np.ndarray, *, cap: float = MAX_COMPONENT_A) -> None:
        self.target = np.asarray(target_xyz, dtype=np.float64)
        self.cap = float(cap)
        self.calls = 0

    def _dist(self, xyz: np.ndarray, mask: np.ndarray) -> float:
        return float(np.linalg.norm((self.target - np.asarray(xyz, dtype=np.float64)) * mask[:, None]))

    def __call__(self, prefix: list[RPTransitionRecordV1], state: RPPhysicalStateV1) -> RPTeacherRecordV1:
        self.calls += 1
        mask = state.mask
        displacement = (self.target - state.xyz) * mask[:, None]
        target = np.clip(displacement, -self.cap, self.cap) * mask[:, None]
        dist = self._dist(state.xyz, mask)
        progress = 1.0 - dist / max(1e-9, float(np.linalg.norm((self.target - state.xyz) * mask[:, None])))
        terms: dict[str, float] = dict.fromkeys(TERM_NAMES, 0.0)
        flow = spectator = 0.0
        last = prefix[-1] if prefix else None
        if last is not None and last.delta_xyz_effective is not None and last.xyz_before is not None:
            prev = self._dist(last.xyz_before, mask)
            increment = float(np.clip((prev - dist) / max(prev, 1e-9), -self._ANCHOR.backtrack, self._ANCHOR.jump))
            delta = np.asarray(last.delta_xyz_effective, dtype=np.float64)
            terms = step_reward(delta=delta, active=mask, target_displacement=target, progress_increment=increment,
                                path_distance=None, status=last.step_status, cost=last.n_gradient_eval,
                                cfg=TEACHER_CONFIG)
            flow = flow_error(delta, target, mask, TEACHER_CONFIG.d0)
            spectator = spectator_error(delta, ~mask, TEACHER_CONFIG.d0)
        return RPTeacherRecordV1(
            reference_irc_id="IRC_FAKE", reference_arc_length=1.0, causal_progress=progress,
            causal_progress_signed=progress, global_aligned_progress=None, target_displacement=displacement,
            target_active_action=target, direction_score=terms["direction_score"], flow_error=flow,
            spectator_error=spectator, reward_direction=terms["reward_direction"],
            reward_progress=terms["reward_progress"], reward_cost=terms["reward_cost"],
            reward_failure=terms["reward_failure"], reward_total=terms["reward_total"], terminal_reward=None,
            teacher_version=self.teacher_version, alignment_version=self.alignment_version,
            reference_access_log_ref=None, reward_perp=terms["reward_perp"], reward_path=terms["reward_path"])

__all__ = ["FakeTeacher", "RPEpisode", "RPRolloutError", "collect_episode", "minimal_legality_check"]
