"""RP relaxed-PES environment -- contract §5.1 step state machine + wrapper.

``relax_step`` (frozen signature) turns one shielded :class:`RPActionV1` into
an :class:`RPTransitionRecordV1`:

* rejected action -> ``ACTION_ILLEGAL``: parent frame kept, **no backend call**;
* legal -> ``build_relax_request`` + ``check_backend`` + ``backend.submit``;
  the evidence is validated (schema, SHA binding, same-frame E/g/XYZ and the
  raw-frame constraint on the frozen ``active_atoms``);
* ``CONVERGED`` / ``MAXITER_SOFT`` accept the frame (soft flag for the latter);
* ``CONSTRAINT_FAIL`` / ``GEOMETRY_FAIL`` hard-terminate (``PHYSICAL_ABORT``);
* ``SCF_FAIL`` halves the executed action once (attempt 2 with
  ``parent_attempt_id``, billed separately); a failed retry hard-terminates;
* ``TIMEOUT`` -> truncated + censored (``censored_timeout``);
* ``PARSER_FAIL`` / launch failures / backend exceptions are *engineering*
  aborts: truncated + censored (``censored_host_circuit_breaker``), never a
  chemical negative.

Alignment: ``delta_xyz_effective`` is the Kabsch-aligned relaxed frame minus
the parent frame; constraint integrity is judged on the **raw** frame only.
Pure numpy; the backend is injected (``RelaxBackend`` protocol).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, fields, replace
from typing import Any, Final

import numpy as np

from pes2ts_core.contracts.rp_actions import (
    RPActionError,
    RPActionV1,
    RPPhysicalStateV1,
)
from pes2ts_core.contracts.rp_frozen import assert_frozen_signature
from pes2ts_core.contracts.rp_records import RPTransitionRecordV1, canonical_sha256
from pes2ts_core.contracts.rp_relax import (
    RelaxBackend,
    RelaxBackendError,
    RelaxOutcome,
    RPPhysicsConfigV1,
    build_relax_request,
    check_backend,
    validate_relax_evidence_v1,
)

ENVIRONMENT_VERSION: Final[str] = "rp_environment_v2"
USABLE_STATUSES: Final[frozenset[str]] = frozenset({"CONVERGED", "MAXITER_SOFT"})
HARD_STATUSES: Final[frozenset[str]] = frozenset({"CONSTRAINT_FAIL", "GEOMETRY_FAIL"})
COST_MISSING_TIMEOUT: Final[str] = "censored_timeout: cpu cost unavailable"
COST_MISSING_ENGINEERING: Final[str] = "engineering abort: cpu cost unavailable"
CONSTRAINT_ISSUE: Final[str] = "frozen active atoms moved"
#: MAXITER_SOFT acceptance (owner ruling 2026-12-05).  A run that exhausted
#: ``MaxIter`` is accepted as a *soft* frame only when it is finite, SCF-converged,
#: the frozen atoms drifted at most ``MAXITER_SOFT_DRIFT_A`` (Å, raw frame), the
#: free atoms are relaxed to the residual-gradient limits below (Eh/bohr) and no
#: pair of atoms collides.  Otherwise the step is a hard ``PHYSICAL_ABORT``.
MAXITER_SOFT_DRIFT_A: Final[float] = 0.020
MAXITER_SOFT_FREE_GRAD_RMS: Final[float] = 0.002
MAXITER_SOFT_FREE_GRAD_MAX: Final[float] = 0.008
SEVERE_COLLISION_A: Final[float] = 0.5


def min_interatomic_distance(xyz: np.ndarray) -> float:
    """Smallest pairwise distance (Å); ``inf`` for fewer than two atoms."""
    d = np.asarray(xyz, dtype=np.float64)[:, None, :] - np.asarray(xyz, dtype=np.float64)[None, :, :]
    dist = np.linalg.norm(d, axis=-1)
    iu = np.triu_indices(len(dist), k=1)
    return float("inf") if iu[0].size == 0 else float(dist[iu].min())


def maxiter_soft_defect(evidence: dict[str, Any], request: dict[str, Any]) -> str | None:
    """Why a real ``MAXITER_SOFT`` frame is NOT soft-acceptable (``None`` when it is)."""
    if evidence.get("kind") != "real":      # fake evidence carries no meaningful residual gradient
        return None
    xyz, proposed, active = evidence.get("xyz"), request["source"]["xyz"], list(request["active_atoms"])  # type: ignore[index]
    if xyz is None or not np.all(np.isfinite(np.asarray(xyz, dtype=np.float64))):
        return "frame is missing or non-finite"
    drift = raw_constraint_violation(xyz, proposed, active)
    if drift > MAXITER_SOFT_DRIFT_A:
        return f"frozen atom drift {drift:.4f} A > {MAXITER_SOFT_DRIFT_A} (MAXITER exit path)"
    grad = evidence.get("gradient")
    if grad is None:
        return "gradient is missing on a MAXITER frame"
    g = np.asarray(grad, dtype=np.float64)
    free = np.ones(g.shape[0], dtype=bool)
    free[np.asarray(active, dtype=int)] = False
    g_free = g[free]
    rms = float(np.sqrt((g_free ** 2).mean())) if g_free.size else 0.0
    peak = float(np.abs(g_free).max()) if g_free.size else 0.0
    if not np.isfinite(rms) or rms > MAXITER_SOFT_FREE_GRAD_RMS or peak > MAXITER_SOFT_FREE_GRAD_MAX:
        return f"free-atom residual gradient rms {rms:.5f} / max {peak:.5f} Eh/bohr above the soft limits"
    gap = min_interatomic_distance(xyz)
    if gap < SEVERE_COLLISION_A:
        return f"severe atomic collision {gap:.3f} A < {SEVERE_COLLISION_A}"
    return None


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------


def kabsch_align(mobile: np.ndarray, reference: np.ndarray, *,
                 weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(aligned, rotation)``: ``mobile`` superposed onto ``reference`` (proper rotation)."""
    mob = np.asarray(mobile, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if mob.shape != ref.shape or mob.ndim != 2 or mob.shape[1] != 3:
        raise RPActionError("KABSCH_SHAPE", "mobile/reference must be equal-shaped [N,3]")
    w = np.ones(len(mob)) if weights is None else np.asarray(weights, dtype=np.float64)
    if not np.any(w > 0):
        raise RPActionError("KABSCH_WEIGHTS", "alignment weights must not vanish")
    w = w / w.sum()
    cm, cr = (w[:, None] * mob).sum(0), (w[:, None] * ref).sum(0)
    h = (mob - cm).T @ (w[:, None] * (ref - cr))
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (mob - cm) @ rot.T + cr, rot


def effective_displacement(xyz_before: np.ndarray, xyz_relaxed_raw: np.ndarray,
                           *, align_mask: np.ndarray | None = None) -> np.ndarray:
    """Kabsch-aligned relaxed frame minus the parent frame (all atoms unless ``align_mask``)."""
    before = np.asarray(xyz_before, dtype=np.float64)
    raw = np.asarray(xyz_relaxed_raw, dtype=np.float64)
    weights = None if align_mask is None else np.asarray(align_mask, dtype=np.float64)
    aligned, _ = kabsch_align(raw, before, weights=weights)
    return aligned - before


def raw_constraint_violation(xyz_relaxed_raw: np.ndarray, xyz_proposed: np.ndarray,
                             active_atoms: list[int] | np.ndarray) -> float:
    """L-infinity displacement of the frozen atoms in the *raw* frame (Å)."""
    idx = np.asarray(list(active_atoms), dtype=int)
    return float(np.max(np.abs(np.asarray(xyz_relaxed_raw)[idx] - np.asarray(xyz_proposed)[idx])))


# ---------------------------------------------------------------------------
# one backend attempt
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AttemptResult:
    status: str
    evidence: dict[str, Any] | None
    evidence_sha256: str | None
    request_sha256: str | None
    wall_seconds: float
    cpu_seconds: float | None
    error: dict[str, str] | None
    raw_xyz: np.ndarray | None
    backend_attempts: tuple[dict[str, object], ...] = ()


def _engineering_error(code: str, detail: str) -> dict[str, str]:
    return {"stage": "environment", "code": code, "detail": detail, "source": "rp_environment"}


def _synthetic_action(executed: np.ndarray, action: RPActionV1) -> RPActionV1:
    """Action record for a re-executed displacement (SCF halving retry)."""
    arr = np.asarray(executed, dtype=np.float32)
    return RPActionV1(action_sampled=arr, action_mean_old=arr, action_std_old=np.ones_like(arr),
                      old_log_prob=0.0, action_executed=arr, shield_intervened=False,
                      shield_code="OK", active_mask=action.active_mask,
                      action_space_sha256=action.action_space_sha256)


def _run_attempt(state: RPPhysicalStateV1, action: RPActionV1, config: RPPhysicsConfigV1,
                 backend: RelaxBackend, *, attempt_id: int, parent_attempt_id: int | None,
                 parent_ref: dict[str, object]) -> AttemptResult:
    """Submit one relax attempt (attempt 2 executes half the action) and judge its evidence."""
    executed = np.asarray(action.action_executed, dtype=np.float64)
    if attempt_id == 1:
        request = build_relax_request(state, action, config, attempt_id=1, parent_attempt_id=None,
                                      request_id=f"{state.episode_id}:{state.step_id}:1",
                                      parent_ref=parent_ref)
    else:
        request = build_relax_request(state, _synthetic_action(0.5 * executed, action), config,
                                      attempt_id=attempt_id, parent_attempt_id=parent_attempt_id,
                                      request_id=f"{state.episode_id}:{state.step_id}:{attempt_id}",
                                      parent_ref=parent_ref)
    t0 = time.monotonic()
    try:
        check_backend(request, backend, allow_fake=backend.kind == "fake")
        outcome: RelaxOutcome = backend.submit(request)
    except RelaxBackendError as exc:
        return AttemptResult("PARSER_FAIL", None, None, str(request["request_sha256"]),
                             time.monotonic() - t0, None, _engineering_error(exc.code, exc.detail), None)
    except Exception as exc:  # backend crash = engineering abort, never a chemical result
        return AttemptResult("PARSER_FAIL", None, None, str(request["request_sha256"]),
                             time.monotonic() - t0, None,
                             _engineering_error("BACKEND_EXCEPTION", f"{type(exc).__name__}: {exc}"),
                             None)
    wall = time.monotonic() - t0
    evidence = dict(outcome.evidence)
    sha = canonical_sha256(evidence)
    issues = validate_relax_evidence_v1(evidence, request=request,
                                        constraint_epsilon_a=config.constraint_epsilon_a)
    if sha != outcome.evidence_sha256:
        issues.append("evidence_sha256 does not bind the evidence payload")
    status = str(evidence.get("status"))
    if status == "MAXITER_SOFT" and issues and all(CONSTRAINT_ISSUE in i for i in issues):
        # MAXITER exit path: the strict epsilon is relaxed to the soft drift limit.
        drift = raw_constraint_violation(evidence["xyz"], request["source"]["xyz"],  # type: ignore[index]
                                         list(request["active_atoms"]))  # type: ignore[index]
        if np.isfinite(drift) and drift <= MAXITER_SOFT_DRIFT_A:
            issues = []
    if issues:
        status = "CONSTRAINT_FAIL" if all(CONSTRAINT_ISSUE in i for i in issues) else "PARSER_FAIL"
    error: dict[str, str] | None = None
    if status in USABLE_STATUSES and status == "MAXITER_SOFT":
        defect = maxiter_soft_defect(evidence, request)
        if defect is not None:
            status = "CONSTRAINT_FAIL" if "drift" in defect else "GEOMETRY_FAIL"
            error = {"stage": "environment", "code": status, "detail": defect, "source": "rp_environment"}
    if status not in USABLE_STATUSES:
        raw_err = evidence.get("error")
        error = error or (dict(raw_err) if isinstance(raw_err, dict) else _engineering_error(status, "; ".join(issues)))
    raw_xyz = None if evidence.get("xyz") is None else np.asarray(evidence["xyz"], dtype=np.float64)  # type: ignore[arg-type]
    cpu_val = evidence.get("cpu_seconds")
    cpu = float(cpu_val) if isinstance(cpu_val, (int, float)) and np.isfinite(cpu_val) else None
    return AttemptResult(status, evidence, sha, str(request["request_sha256"]), wall, cpu, error,
                         raw_xyz, tuple(outcome.attempts))


# ---------------------------------------------------------------------------
# relax_step
# ---------------------------------------------------------------------------


def _with_cost_source(record: RPTransitionRecordV1, source: str) -> RPTransitionRecordV1:
    """Tag ``cost_source`` (contract amendment 2729f21) when the record type carries it."""
    if "cost_source" in {f.name for f in fields(RPTransitionRecordV1)}:
        return replace(record, cost_source=source)
    return record


def _build_record(state: RPPhysicalStateV1, action: RPActionV1, config: RPPhysicsConfigV1, *,
                  xyz_proposed: np.ndarray, attempts: list[AttemptResult], status: str,
                  terminated: bool, truncated: bool, reason: str | None, censored: str | None,
                  parent_sha: str | None, start_energy: float | None,
                  cost_source: str) -> RPTransitionRecordV1:
    before = np.asarray(state.xyz, dtype=np.float64)
    usable = status in USABLE_STATUSES
    last = attempts[-1] if attempts else None
    evidence = last.evidence if (usable and last is not None) else None
    raw = last.raw_xyz if (usable and last is not None and last.raw_xyz is not None) else None
    delta = None if raw is None else effective_displacement(before, raw)
    energy = None if evidence is None else evidence.get("energy")
    cpu_total, cpu_known = 0.0, True
    n_energy = n_grad = n_iter = 0
    for att in attempts:
        cpu_known &= att.cpu_seconds is not None
        cpu_total += att.cpu_seconds or 0.0
        if att.evidence:
            n_energy += int(att.evidence.get("n_energy_eval") or 0)
            n_grad += int(att.evidence.get("n_gradient_eval") or 0)
            n_iter += int(att.evidence.get("n_iterations") or 0)
    cost_missing = None
    if not cpu_known:
        cost_missing = COST_MISSING_TIMEOUT if status == "TIMEOUT" else COST_MISSING_ENGINEERING
    grad = None if evidence is None else evidence.get("gradient")
    charge = None if evidence is None else evidence.get("partial_charge")
    cmask = None if evidence is None else evidence.get("partial_charge_mask")
    return _with_cost_source(RPTransitionRecordV1(
        reaction_id=state.reaction_id, episode_id=state.episode_id, step_id=state.step_id,
        policy_version=state.policy_version, physics_version=config.physics_version,
        parent_record_sha256=parent_sha, atomic_numbers=state.atomic_numbers,
        active_mask=state.active_mask, xyz_before=before, action_sampled=action.action_sampled,
        action_executed=action.action_executed, xyz_proposed=xyz_proposed,
        xyz_relaxed_raw=raw, xyz_relaxed_aligned=None if raw is None else raw + delta,
        delta_xyz_effective=delta, action_mean_old=action.action_mean_old,
        action_std_old=action.action_std_old, old_log_prob=action.old_log_prob,
        shield_intervened=action.shield_intervened, shield_code=action.shield_code,
        step_status=status, orca_status=None if last is None or last.evidence is None
        else str(last.evidence.get("status")),
        request_ref=None if last is None else last.request_sha256,
        evidence_ref=None if last is None else last.evidence_sha256,
        energy_absolute=None if energy is None else float(energy),
        energy_relative=None if (energy is None or start_energy is None) else float(energy) - start_energy,
        gradient_raw=None if grad is None else np.asarray(grad, dtype=np.float64),
        partial_charge=None if charge is None else np.asarray(charge, dtype=np.float64),
        partial_charge_mask=None if cmask is None else np.asarray(cmask, dtype=bool),
        wiberg=None if evidence is None else evidence.get("wiberg"),
        n_attempts=max(1, len(attempts)), retry_count=max(0, len(attempts) - 1),
        n_energy_eval=n_energy or None, n_gradient_eval=n_grad or None, n_orca_iterations=n_iter or None,
        cpu_seconds=cpu_total if cpu_known else None,
        wall_seconds=float(sum(a.wall_seconds for a in attempts)),
        terminated=terminated, truncated=truncated, termination_reason=reason,
        censored_reason=censored, cost_missing_reason=cost_missing,
        physics_detail=None if last is None or last.error is None else str(last.error.get("detail"))[:300],
    ), cost_source)


def physical_step(state: RPPhysicalStateV1, action: RPActionV1, *, backend: RelaxBackend,
                  config: RPPhysicsConfigV1, parent_record_sha256: str | None = None,
                  episode_start_energy: float | None = None) -> RPTransitionRecordV1:
    """``relax_step`` plus identity plumbing (parent record SHA, episode start energy)."""
    if tuple(state.active_mask) != tuple(action.active_mask):
        raise RPActionError("MASK_MISMATCH", "state and action masks differ")
    if episode_start_energy is None and state.energy_absolute is not None and state.energy_relative is not None:
        episode_start_energy = float(state.energy_absolute) - float(state.energy_relative)
    before = np.asarray(state.xyz, dtype=np.float64)
    sampled = np.asarray(action.action_sampled, dtype=np.float64)
    common: dict[str, Any] = {"parent_sha": parent_record_sha256, "start_energy": episode_start_energy}

    if action.action_executed is None:  # typed rejection: no QC, parent frame kept, failure logged
        proposed = before + (sampled if np.all(np.isfinite(sampled)) else 0.0)
        return _build_record(state, action, config, xyz_proposed=proposed, attempts=[],
                             status="ACTION_ILLEGAL", terminated=False, truncated=False,
                             reason=None, censored=None, cost_source="unattempted", **common)

    executed = np.asarray(action.action_executed, dtype=np.float64)
    cost_source = "fake" if backend.kind == "fake" else "local_orca"
    parent_ref: dict[str, object] = {"parent_record_sha256": parent_record_sha256,
                                     "action_space_sha256": action.action_space_sha256}
    attempts = [_run_attempt(state, action, config, backend, attempt_id=1,
                             parent_attempt_id=None, parent_ref=parent_ref)]
    if attempts[0].status == "SCF_FAIL" and config.max_attempts >= 2:
        retry_ref = {**parent_ref, "parent_evidence_sha256": attempts[0].evidence_sha256}
        attempts.append(_run_attempt(state, action, config, backend, attempt_id=2,
                                     parent_attempt_id=1, parent_ref=retry_ref))
    status = attempts[-1].status
    flags: dict[str, Any] = {"terminated": False, "truncated": False, "reason": None, "censored": None}
    if status in HARD_STATUSES or status == "SCF_FAIL":
        flags.update(terminated=True, reason="PHYSICAL_ABORT")
    elif status == "TIMEOUT":
        flags.update(truncated=True, reason="EXTERNAL_TRUNCATION", censored="censored_timeout")
    elif status not in USABLE_STATUSES:  # PARSER_FAIL and anything unknown: engineering abort
        status = "PARSER_FAIL"
        flags.update(truncated=True, reason="EXTERNAL_TRUNCATION", censored="censored_host_circuit_breaker")
    return _build_record(state, action, config, xyz_proposed=before + executed, attempts=attempts,
                         status=status, cost_source=cost_source, **flags, **common)


def relax_step(state: RPPhysicalStateV1, action: RPActionV1, *, backend: RelaxBackend,
               config: RPPhysicsConfigV1) -> RPTransitionRecordV1:
    """Advance one physical step (frozen signature); see the module docstring."""
    assert_frozen_signature(relax_step, "relax_step")
    return physical_step(state, action, backend=backend, config=config)



def __getattr__(name: str) -> Any:
    """Lazy re-export of the episode wrapper lives in ``rp_env_wrapper`` (size cap)."""
    if name in {"RPEnvironment", "decrement_budget", "next_physics_state", "exhausted_budget",
                "ENV_TERMINAL"}:
        from pes2ts_core.generation.planning import rp_env_wrapper

        return getattr(rp_env_wrapper, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ENVIRONMENT_VERSION",
    "HARD_STATUSES",
    "MAXITER_SOFT_DRIFT_A",
    "MAXITER_SOFT_FREE_GRAD_MAX",
    "MAXITER_SOFT_FREE_GRAD_RMS",
    "SEVERE_COLLISION_A",
    "USABLE_STATUSES",
    "effective_displacement",
    "kabsch_align",
    "maxiter_soft_defect",
    "min_interatomic_distance",
    "physical_step",
    "raw_constraint_violation",
    "relax_step",
]
