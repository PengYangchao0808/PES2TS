"""Episode wrapper around ``relax_step``: budget bookkeeping, termination reasons, control.

``RPEnvironment.reset(state)`` / ``step(action)`` consume shielded
:class:`~pes2ts_core.contracts.rp_actions.RPActionV1` records and return
``(next_state, record, info)``.  Termination reasons: ``BUDGET_STOP``
(step limit or frozen gradient/CPU/wall budget), ``PHYSICAL_ABORT`` (hard
step failure), ``EXTERNAL_TRUNCATION`` (censored engineering aborts/timeouts,
host cancellation), ``STAGNATION_STOP`` / ``CANDIDATE_SUBMIT`` (via an
injected deterministic controller such as
:class:`~pes2ts_core.generation.planning.rp_candidates.RPCandidateBuffer`)
and ``FALLBACK_STOP`` (external).  Pure numpy; no torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np

from pes2ts_core.contracts.rp_actions import (
    MAX_STEPS,
    RPActionError,
    RPActionV1,
    RPBudget,
    RPPhysicalStateV1,
)
from pes2ts_core.contracts.rp_records import RPTransitionRecordV1
from pes2ts_core.contracts.rp_relax import RelaxBackend, RPPhysicsConfigV1
from pes2ts_core.generation.planning.rp_environment import (
    USABLE_STATUSES,
    physical_step,
)


def decrement_budget(budget: RPBudget, record: RPTransitionRecordV1) -> RPBudget | None:
    """Return the remaining budget after ``record`` or ``None`` when exhausted."""
    steps, grads = budget.steps - 1, budget.gradient_calls - int(record.n_gradient_eval or 0)
    cpu = budget.cpu_seconds - float(record.cpu_seconds or 0.0)
    wall = budget.wall_seconds - float(record.wall_seconds or 0.0)
    if steps <= 0 or grads <= 0 or cpu <= 0.0 or wall <= 0.0:
        return None
    return RPBudget(steps=steps, gradient_calls=grads, cpu_seconds=cpu, wall_seconds=wall)


def exhausted_budget() -> RPBudget:
    """Positive floor budget written into the terminal observation (all but exhausted)."""
    return RPBudget(steps=1, gradient_calls=1, cpu_seconds=1e-9, wall_seconds=1e-9)


def next_physics_state(state: RPPhysicalStateV1, record: RPTransitionRecordV1,
                       config: RPPhysicsConfigV1, budget: RPBudget) -> RPPhysicalStateV1:
    """Observation for the next step: the accepted relaxed frame, otherwise the parent frame."""
    accepted = record.step_status in USABLE_STATUSES and record.xyz_relaxed_raw is not None
    return RPPhysicalStateV1(
        reaction_id=state.reaction_id, episode_id=state.episode_id, step_id=state.step_id + 1,
        atomic_numbers=state.atomic_numbers,
        xyz=np.asarray(record.xyz_relaxed_raw if accepted else state.xyz, dtype=np.float64),
        charge=state.charge, multiplicity=state.multiplicity,
        reaction_graph_ref=state.reaction_graph_ref, active_mask=state.active_mask,
        energy_absolute=record.energy_absolute, energy_relative=record.energy_relative,
        gradient=record.gradient_raw, partial_charge=record.partial_charge,
        partial_charge_mask=record.partial_charge_mask, wiberg_ref=record.wiberg,
        process_pred=record.process_pred, previous_delta_eff=record.delta_xyz_effective,
        budget_remaining=budget, physics_quality=record.step_status if accepted else "UNOBSERVED",
        physics_version=config.physics_version, policy_version=state.policy_version,
    )


ENV_TERMINAL: Final[frozenset[str]] = frozenset(
    {"PHYSICAL_ABORT", "CANDIDATE_SUBMIT", "STAGNATION_STOP", "FALLBACK_STOP"})


@dataclass
class RPEnvironment:
    """Episode wrapper: budget bookkeeping, termination reasons, candidate control.

    ``step`` consumes a shielded :class:`RPActionV1` and returns
    ``(next_state, record, info)``.  ``controller`` (optional) is any object with
    ``observe(record) -> events`` whose events may expose ``termination_reason``
    (``RPCandidateBuffer`` implements it).  Once ended the environment refuses
    further steps (``EPISODE_DONE``).
    """

    backend: RelaxBackend
    config: RPPhysicsConfigV1
    max_steps: int = MAX_STEPS
    controller: Any = None
    state: RPPhysicalStateV1 | None = None
    start_energy: float | None = None
    last_record_sha: str | None = None
    termination_reason: str | None = None
    records: list[RPTransitionRecordV1] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise RPActionError("BUDGET_INVALID", "max_steps must be positive")

    def reset(self, state: RPPhysicalStateV1) -> RPPhysicalStateV1:
        self.state, self.start_energy, self.last_record_sha = state, state.energy_absolute, None
        self.termination_reason, self.records = None, []
        return state

    @property
    def done(self) -> bool:
        return self.termination_reason is not None

    def make_action(self, sampled: np.ndarray, *, mean: np.ndarray | float, std: np.ndarray | float,
                    previous_xyz: np.ndarray | None = None) -> RPActionV1:
        """Shield a raw sample against the current state and build the action record."""
        from pes2ts_core.generation.planning.rp_shield import decide_action

        if self.state is None:
            raise RPActionError("ENV_NOT_RESET", "call reset(state) first")
        return decide_action(self.state, self.state.action_space(), sampled, mean=mean, std=std,
                             previous_xyz=previous_xyz)

    def step(self, action: RPActionV1) -> tuple[RPPhysicalStateV1, RPTransitionRecordV1, dict[str, Any]]:
        if self.state is None:
            raise RPActionError("ENV_NOT_RESET", "call reset(state) first")
        if self.done:
            raise RPActionError("EPISODE_DONE", f"episode ended with {self.termination_reason}")
        state = self.state
        record = physical_step(state, action, backend=self.backend, config=self.config,
                               parent_record_sha256=self.last_record_sha,
                               episode_start_energy=self.start_energy)
        if self.start_energy is None and record.energy_absolute is not None:
            self.start_energy = float(record.energy_absolute)
            record = replace(record, energy_relative=0.0)
        info: dict[str, Any] = {"control": None}
        budget = exhausted_budget() if state.budget_remaining is None else None
        if state.budget_remaining is not None:
            budget = decrement_budget(state.budget_remaining, record)
            if budget is None and not (record.terminated or record.truncated):
                record = replace(record, terminated=True, termination_reason="BUDGET_STOP")
        if record.terminated or record.truncated:
            self.termination_reason = str(record.termination_reason)
        elif state.step_id + 1 >= self.max_steps:
            record = replace(record, terminated=True, termination_reason="BUDGET_STOP")
            self.termination_reason = "BUDGET_STOP"
        elif self.controller is not None and record.step_status in USABLE_STATUSES:
            info["control"] = self.controller.observe(record)
            reason = getattr(info["control"], "termination_reason", None)
            if reason in ("CANDIDATE_SUBMIT", "STAGNATION_STOP"):
                record = replace(record, terminated=True, termination_reason=reason)
                self.termination_reason = reason
        self.records.append(record)
        self.last_record_sha = record.record_sha256()
        budget = budget if budget is not None else exhausted_budget()
        self.state = next_physics_state(state, record, self.config, budget)
        return self.state, record, info

    def external_stop(self, reason: str, *, censored_reason: str | None = None) -> None:
        """Host cancellation / circuit breaker / classic fallback entry (outside the physics loop)."""
        if reason not in ("EXTERNAL_TRUNCATION", "FALLBACK_STOP"):
            raise RPActionError("TERMINATION_UNKNOWN", reason)
        self.termination_reason = reason
        if self.records and self.state is not None:
            truncated = reason == "EXTERNAL_TRUNCATION"
            self.records[-1] = replace(
                self.records[-1], terminated=not truncated, truncated=truncated,
                termination_reason=reason,
                censored_reason=censored_reason or ("censored_cancelled" if truncated else None))
            self.state = next_physics_state(self.state, self.records[-1], self.config,
                                            exhausted_budget())


__all__ = [
    "ENV_TERMINAL",
    "RPEnvironment",
    "decrement_budget",
    "exhausted_budget",
    "next_physics_state",
]
