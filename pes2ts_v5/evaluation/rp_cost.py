"""RP-RL cost ledgers (sampling / training / validation) with full-attempt billing.

Every physics attempt is billed separately: an SCF-halving retry (``n_attempts``
> 1) becomes its own ledger line; rejected actions (shield ``REJECT_*``),
timeouts, failed steps and cache hits (cost 0, producer reference kept) are
counted, never dropped.  A missing cost stays ``None`` with a reason -- a
silent zero is rejected by :func:`pes2ts_core.flywheel.cost_ledger`, which is
reused here (never copied) together with :func:`aggregate_costs`.

The per-reaction roll-up mirrors ``RPValidationCostV1``; ``cost_per_success``
is ``None`` when ``n_successes == 0`` (safe denominator).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from pes2ts_core.contracts.rp_records import COST_SCHEMA_VERSION, RPValidationCostV1
from pes2ts_core.flywheel import aggregate_costs, cost_ledger

COST_LEDGER_SCHEMA = "pes2ts_rp_cost_ledger_v1"
REJECT_PREFIX = "REJECT"
TIMEOUT_STATUSES = frozenset({"timeout", "wall_timeout", "orca_timeout"})
FAILED_STATUSES = frozenset({"failed", "scf_failed", "orca_failed", "constraint_violation"})
CACHE_HIT_MARKERS = ("cache_hit", "cache")
MISSING_COST_DEFAULT_REASON = "cost_not_recorded"

Row = Mapping[str, Any]


class RPCostError(ValueError):
    """Typed rejection for malformed cost inputs."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _status(row: Row) -> str:
    return str(row.get("step_status") or "").lower()


def _orca_status(row: Row) -> str:
    return str(row.get("orca_status") or "").lower()


def is_cache_hit(row: Row) -> bool:
    return any(m in _status(row) or m in _orca_status(row) for m in CACHE_HIT_MARKERS)


def is_rejected(row: Row) -> bool:
    return bool(row.get("shield_intervened")) and str(row.get("shield_code") or "").startswith(
        REJECT_PREFIX)


def _split_total(value: int | None, n: int) -> list[int | None]:
    if value is None:
        return [None] * n
    base, extra = divmod(int(value), n)
    return [base + (1 if k < extra else 0) for k in range(n)]


def transition_attempts(row: Row) -> list[dict[str, Any]]:
    """Expand one transition into per-attempt cost ledgers (retries billed apart)."""
    raw_attempts = row.get("n_attempts")
    n_attempts = 1 if raw_attempts is None else int(raw_attempts)
    if n_attempts < 1:
        raise RPCostError("ATTEMPTS_INVALID", f"n_attempts={n_attempts}")
    cache_hit = is_cache_hit(row)
    energies = [0] * n_attempts if cache_hit else _split_total(row.get("n_energy_eval"), n_attempts)
    gradients = [0] * n_attempts if cache_hit else _split_total(row.get("n_gradient_eval"), n_attempts)
    cpu = row.get("cpu_seconds")
    reason = row.get("cost_missing_reason") or MISSING_COST_DEFAULT_REASON
    cpu_parts = ([None] * n_attempts if cpu is None
                 else [float(cpu) / n_attempts] * n_attempts)
    wall_parts = _split_total(row.get("wall_seconds") and int(round(float(row["wall_seconds"]) * 1e6)),
                              n_attempts)
    attempts: list[dict[str, Any]] = []
    for k in range(n_attempts):
        ledger = cost_ledger(
            cost_id=f"{row.get('episode_id')}:{row.get('step_id')}:a{k}",
            n_energy=energies[k] or 0, n_gradient=gradients[k] or 0, n_hessian=0,
            n_optts_trials=0, cpu_seconds=cpu_parts[k],
            cpu_seconds_reason=None if cpu_parts[k] is not None else reason,
            allocated_core_seconds=cpu_parts[k],
            allocated_core_seconds_reason=None if cpu_parts[k] is not None else reason,
            cost_source="cache" if cache_hit else "local_orca",
        )
        ledger.update({
            "attempt_index": k, "is_retry": k > 0,
            "episode_id": row.get("episode_id"), "step_id": row.get("step_id"),
            "reaction_id": row.get("reaction_id"),
            "wall_seconds": None if wall_parts[k] is None else wall_parts[k] / 1e6,  # type: ignore[operator]
            "cache_hit": cache_hit,
            "producer_ref": row.get("evidence_ref") if cache_hit else None,
            "status": _status(row), "orca_status": row.get("orca_status"),
        })
        attempts.append(ledger)
    return attempts


def _sum_or_none(values: Iterable[float | None]) -> float | None:
    vals = list(values)
    return None if any(v is None for v in vals) else float(sum(v for v in vals if v is not None))


def aggregate_attempts(attempts: Iterable[Row]) -> dict[str, Any]:
    ledgers = [dict(a) for a in attempts]
    aggregate = aggregate_costs(ledgers) if ledgers else {
        "N_energy": 0, "N_gradient": 0, "N_Hessian": 0, "N_OptTS_trials": 0,
        "cpu_seconds": None, "allocated_core_seconds": None, "n_root_ledgers": 0,
        "n_ledgers_total": 0}
    missing = sorted({a["cpu_seconds_reason"] for a in ledgers
                      if a.get("cpu_seconds") is None and a.get("cpu_seconds_reason")})
    counts = {
        "n_attempts": len(ledgers),
        "n_retries": sum(1 for a in ledgers if a.get("is_retry")),
        "n_rejected_actions": 0, "n_failed_steps": 0, "n_timeouts": 0, "n_cache_hits": 0,
        "n_missing_cost": sum(1 for a in ledgers if a.get("cpu_seconds") is None), 
    }
    return {"aggregate": aggregate, "missing_reasons": missing, "counts": counts}


def _ledgers_for(transitions: Iterable[Row], *, kind: str, run_id: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in transitions:
        for attempt in transition_attempts(row):
            attempt["cost_id"] = f"{run_id}/{kind}/{attempt['cost_id']}"
            attempt["n_energy_eval"] = row.get("n_energy_eval")
            attempt["n_gradient_eval"] = row.get("n_gradient_eval")
            out.append(attempt)
    return out


def _step_counts(transitions: list[Row]) -> dict[str, int]:
    return {
        "n_rejected_actions": sum(1 for t in transitions if is_rejected(t)),
        "n_failed_steps": sum(1 for t in transitions if _status(t) in FAILED_STATUSES),
        "n_timeouts": sum(1 for t in transitions if _status(t) in TIMEOUT_STATUSES
                          or "timeout" in _orca_status(t)),
    }


def sampling_ledger(transitions: Iterable[Row], *, run_id: str) -> dict[str, Any]:
    """Rollout sampling cost: every physics attempt of every transition."""
    rows = list(transitions)
    ledgers = _ledgers_for(rows, kind="sampling", run_id=run_id)
    roll = aggregate_attempts(ledgers)
    roll["counts"].update(_step_counts(rows))
    roll["counts"]["n_cache_hits"] = sum(1 for t in rows if is_cache_hit(t))
    return {"schema_version": COST_LEDGER_SCHEMA, "kind": "sampling", "run_id": run_id,
            "n_transitions": len(rows), "ledgers": ledgers, **roll}


def training_ledger(episodes: Iterable[Row], transitions: Iterable[Row], *,
                    run_id: str) -> dict[str, Any]:
    """Cost of the ``interaction_train`` role only (checkpoint_select excluded)."""
    eps = [e for e in episodes if e.get("role") == "interaction_train"]
    keep = {e.get("episode_id") for e in eps}
    rows = [t for t in transitions if t.get("episode_id") in keep]
    ledgers = _ledgers_for(rows, kind="training", run_id=run_id)
    roll = aggregate_attempts(ledgers)
    roll["counts"].update(_step_counts(rows))
    return {"schema_version": COST_LEDGER_SCHEMA, "kind": "training", "run_id": run_id,
            "n_episodes": len(eps), "n_transitions": len(rows), "ledgers": ledgers, **roll}


def _per_reaction(reaction_id: str, eps: list[Row], rows: list[Row]) -> dict[str, Any]:
    attempts = [a for t in rows for a in transition_attempts(t)]
    aggregate = aggregate_costs([dict(a) for a in attempts]) if attempts else None
    cpu = _sum_or_none(e.get("total_cpu_seconds") for e in eps)
    wall = _sum_or_none(e.get("total_wall_seconds") for e in eps)
    missing = sorted({*(e.get("censored_reason") for e in eps if not e.get("cost_complete", True)
                        and e.get("censored_reason")),
                      *(t.get("cost_missing_reason") for t in rows
                        if t.get("cost_missing_reason"))})
    missing = [m for m in missing if m]
    complete = cpu is not None and wall is not None and not missing
    counts = _step_counts(rows)
    n_retries = sum(int(t.get("retry_count") or 0) for t in rows)
    n_timeouts = max(counts["n_timeouts"],
                     sum(1 for e in eps if "timeout" in str(e.get("termination_reason") or "")))
    payload: dict[str, Any] = {
        "schema_version": COST_SCHEMA_VERSION, "reaction_id": reaction_id,
        "N_energy": aggregate["N_energy"] if aggregate else 0,
        "N_gradient": aggregate["N_gradient"] if aggregate else 0,
        "N_Hessian": 0, "N_OptTS_trials": sum(1 for e in eps if e.get("optts_result") != "unattempted"),
        "cpu_core_hours": None if cpu is None else cpu / 3600.0,
        "allocated_core_hours": None if cpu is None else cpu / 3600.0,
        "wall_seconds": None if wall is None else wall,
        "n_episodes": len(eps), "n_retries": n_retries, **counts, "n_timeouts": n_timeouts,
        "n_successes": sum(1 for e in eps if e.get("verified_target_ts") is True),
        "cache_hits": sum(1 for t in rows if is_cache_hit(t)),
        "cost_complete": complete, "missing_reason": None if complete else ";".join(missing or ["cost_null"]),
        "n_attempts": len(attempts),
        "cost_per_success": (None if wall is None or not any(e.get("verified_target_ts") is True
                                                           for e in eps)
                             else wall / sum(1 for e in eps if e.get("verified_target_ts") is True)),
    }
    return payload


def aggregate_run_cost(episodes: Iterable[Row], transitions: Iterable[Row]
                       ) -> dict[str, dict[str, Any]]:
    """Per-reaction ``RPValidationCostV1``-like payloads keyed by reaction_id."""
    eps_by: dict[str, list[Row]] = {}
    for e in episodes:
        eps_by.setdefault(str(e.get("reaction_id")), []).append(e)
    rows_by: dict[str, list[Row]] = {}
    for t in transitions:
        rows_by.setdefault(str(t.get("reaction_id")), []).append(t)
    return {rid: _per_reaction(rid, eps_by.get(rid, []), rows_by.get(rid, []))
            for rid in sorted(set(eps_by) | set(rows_by))}


def validation_ledger(episodes: Iterable[Row], transitions: Iterable[Row], *,
                      run_id: str) -> dict[str, Any]:
    per_reaction = aggregate_run_cost(episodes, transitions)
    rows = list(transitions)
    ledgers = _ledgers_for(rows, kind="validation", run_id=run_id)
    roll = aggregate_attempts(ledgers)
    roll["counts"].update(_step_counts(rows))
    complete = all(p["cost_complete"] for p in per_reaction.values())
    return {"schema_version": COST_LEDGER_SCHEMA, "kind": "validation", "run_id": run_id,
            "per_reaction": per_reaction, "ledgers": ledgers,
            "cost_complete": complete, **roll}


def to_validation_cost(payload: Row) -> RPValidationCostV1:
    """Build the frozen record; refused (``COST_INCOMPLETE``) when cost is missing."""
    if not payload.get("cost_complete", True):
        raise RPCostError("COST_INCOMPLETE", str(payload.get("missing_reason")))
    fields = {f: payload[f] for f in RPValidationCostV1.__dataclass_fields__ if f in payload}
    for name in ("cpu_core_hours", "allocated_core_hours", "wall_seconds"):
        if not math.isfinite(float(fields[name])):
            raise RPCostError("COST_INVALID", name)
    return RPValidationCostV1(**fields)


__all__ = [
    "COST_LEDGER_SCHEMA", "FAILED_STATUSES", "REJECT_PREFIX", "TIMEOUT_STATUSES",
    "RPCostError", "aggregate_attempts", "aggregate_run_cost", "is_cache_hit", "is_rejected",
    "sampling_ledger", "to_validation_cost", "training_ledger", "transition_attempts",
    "validation_ledger",
]
