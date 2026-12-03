"""RP-RL relax request / evidence contracts and the ``RelaxBackend`` protocol.

Frozen schema layer for the V7.0 high-frequency physics loop (contract §3.3,
§3.4).  The request describes *scientific intent only* (atoms, proposed
coordinates, charge/multiplicity, which atoms are frozen, method, limits);
the backend decides how to execute it.  Two implementations exist:

* ``pes2ts_core.integration.local_orca`` -- ``LocalOrcaRelaxBackend`` (real,
  local ORCA 6.1.1; the only module allowed to spawn the binary);
* ``pes2ts_core.generation.planning.rp_fake_backend`` -- ``FakeRelaxBackend``
  (tests only; evidence is labelled ``kind="fake"``).

Nothing in this module imports torch or launches a process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, Mapping, Protocol, runtime_checkable

import numpy as np

from pes2ts_core.contracts.rp_actions import RPActionError, RPActionV1, RPPhysicalStateV1
from pes2ts_core.contracts.rp_records import RPRecordError, canonical_sha256

REQUEST_SCHEMA_VERSION: Final[str] = "pes2ts_rp_relax_request_v1"
EVIDENCE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_relax_evidence_v1"

EVIDENCE_STATUSES: Final[tuple[str, ...]] = (
    "CONVERGED", "MAXITER_SOFT", "SCF_FAIL", "GEOMETRY_FAIL", "TIMEOUT", "PARSER_FAIL",
    "CONSTRAINT_FAIL", "LAUNCH_FAIL",
)

REQUIRED_REQUEST_KEYS: Final[frozenset[str]] = frozenset({
    "schema_version", "request_id", "episode_id", "step_id", "attempt_id", "source",
    "active_atoms", "method", "limits", "parent", "request_sha256",
})
REQUIRED_EVIDENCE_KEYS: Final[frozenset[str]] = frozenset({
    "schema_version", "kind", "request_sha256", "engine", "method", "status", "xyz",
    "energy", "gradient", "gradient_available", "charge_available", "wbo_available",
    "opt_converged", "scf_converged", "n_energy_eval", "n_gradient_eval", "n_iterations",
    "cpu_seconds", "wall_seconds", "attempt_id", "parent_attempt_id", "error",
})
REQUIRED_SOURCE_KEYS: Final[frozenset[str]] = frozenset({
    "atomic_numbers", "xyz", "charge", "multiplicity", "atom_order_sha256",
})


class RPPhysicsConfigV1:
    """Frozen physics/execution parameters of one campaign (dataclass)."""

    __slots__ = (
        "method", "orca_version", "maxiter", "opt_level", "threads", "wall_timeout_s",
        "constraint_epsilon_a", "max_attempts", "keep_output", "physics_version",
    )

    def __init__(
        self,
        *,
        method: str = "GFN2-xTB",
        orca_version: str = "6.1.1",
        maxiter: int = 25,
        opt_level: str = "LooseOpt",
        threads: int = 1,
        wall_timeout_s: float = 120.0,
        constraint_epsilon_a: float = 1e-4,
        max_attempts: int = 2,
        keep_output: str = "failure_only",
        physics_version: str = "local_orca_6_1_1_gfn2xtb_v1",
    ) -> None:
        if maxiter <= 0 or threads != 1 or max_attempts not in (1, 2):
            raise RPActionError("PHYSICS_CONFIG_INVALID", "maxiter>0, threads==1, attempts in {1,2}")
        if wall_timeout_s <= 0.0 or constraint_epsilon_a <= 0.0:
            raise RPActionError("PHYSICS_CONFIG_INVALID", "timeout/epsilon must be positive")
        if keep_output not in ("failure_only", "always", "never"):
            raise RPActionError("PHYSICS_CONFIG_INVALID", f"keep_output {keep_output!r}")
        self.method = method
        self.orca_version = orca_version
        self.maxiter = maxiter
        self.opt_level = opt_level
        self.threads = threads
        self.wall_timeout_s = wall_timeout_s
        self.constraint_epsilon_a = constraint_epsilon_a
        self.max_attempts = max_attempts
        self.keep_output = keep_output
        self.physics_version = physics_version

    def to_payload(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__slots__}

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "RPPhysicsConfigV1":
        return cls(**{k: v for k, v in payload.items() if k in cls.__slots__})


def atom_order_sha256(atomic_numbers: tuple[int, ...] | list[int]) -> str:
    ints = [int(z) for z in atomic_numbers]
    return canonical_sha256({"atomic_numbers": ints})


def build_relax_request(
    state: RPPhysicalStateV1,
    action: RPActionV1,
    config: RPPhysicsConfigV1,
    *,
    attempt_id: int = 1,
    parent_attempt_id: int | None = None,
    request_id: str | None = None,
    parent_ref: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build a ``pes2ts_rp_relax_request_v1`` payload (frozen signature).

    The proposed geometry is ``state.xyz + action.action_executed``.  A rejected
    action (``action_executed is None``) never reaches this function via the
    environment; calling it with one is a typed rejection.
    """
    if action.action_executed is None:
        raise RPActionError("ACTION_REJECTED", "a rejected action cannot build a relax request")
    if tuple(state.active_mask) != tuple(action.active_mask):
        raise RPActionError("MASK_MISMATCH", "state and action masks differ")
    xyz_proposed = np.asarray(state.xyz, dtype=np.float64) + np.asarray(
        action.action_executed, dtype=np.float64)
    if not np.all(np.isfinite(xyz_proposed)):
        raise RPActionError("XYZ_NONFINITE", "proposed geometry is non-finite")
    active_atoms = sorted(i for i, flag in enumerate(state.active_mask) if flag)
    rid = request_id or f"{state.episode_id}:{state.step_id}:{attempt_id}"
    request: dict[str, object] = {
        "schema_version": REQUEST_SCHEMA_VERSION,
        "request_id": rid,
        "episode_id": state.episode_id,
        "step_id": state.step_id,
        "attempt_id": int(attempt_id),
        "source": {
            "atomic_numbers": [int(z) for z in state.atomic_numbers],
            "xyz": xyz_proposed.astype(float).tolist(),
            "charge": int(state.charge),
            "multiplicity": int(state.multiplicity),
            "atom_order_sha256": atom_order_sha256(state.atomic_numbers),
        },
        "active_atoms": active_atoms,
        "method": {
            "engine": "orca",
            "version": config.orca_version,
            "method": config.method,
            "opt_level": config.opt_level,
            "maxiter": config.maxiter,
            "threads": config.threads,
            "solvent": None,
        },
        "limits": {
            "cpu": 1,
            "wall_timeout_s": config.wall_timeout_s,
            "constraint_epsilon_a": config.constraint_epsilon_a,
            "keep_output": config.keep_output,
        },
        "parent": {
            "attempt_id": parent_attempt_id,
            "action_sha256": canonical_sha256(
                {"action_executed": action.action_executed.astype(float).tolist()}),
            "state_sha256": state.state_sha256(),
            "action_space_sha256": action.action_space_sha256,
            "physics_version": config.physics_version,
            "policy_version": state.policy_version,
            **dict(parent_ref or {}),
        },
    }
    request["request_sha256"] = canonical_sha256(request)
    return request


def validate_relax_request(request: Mapping[str, object]) -> list[str]:
    """Return a list of issues (empty == valid)."""
    issues: list[str] = []
    missing = sorted(REQUIRED_REQUEST_KEYS - set(request))
    if missing:
        issues.append(f"missing keys: {missing}")
        return issues
    if request["schema_version"] != REQUEST_SCHEMA_VERSION:
        issues.append("schema_version mismatch")
    source = request["source"]
    if not isinstance(source, Mapping) or not REQUIRED_SOURCE_KEYS <= set(source):
        issues.append("source incomplete")
        return issues
    xyz = np.asarray(source["xyz"], dtype=np.float64)  # type: ignore[index,arg-type]
    z = list(source["atomic_numbers"])  # type: ignore[index,arg-type]
    if xyz.shape != (len(z), 3) or not np.all(np.isfinite(xyz)):
        issues.append("source.xyz shape/non-finite")
    if atom_order_sha256(z) != source["atom_order_sha256"]:  # type: ignore[index,arg-type]
        issues.append("atom_order_sha256 mismatch")
    active = request["active_atoms"]
    if not isinstance(active, list) or not active:
        issues.append("active_atoms must be a non-empty list")
    elif any((not isinstance(i, int)) or i < 0 or i >= len(z) for i in active):
        issues.append("active_atoms out of range")
    elif active != sorted(set(active)):
        issues.append("active_atoms must be sorted and unique")
    body = {k: v for k, v in request.items() if k != "request_sha256"}
    if request["request_sha256"] != canonical_sha256(body):
        issues.append("request_sha256 mismatch")
    return issues


def validate_relax_evidence_v1(
    evidence: Mapping[str, object],
    *,
    request: Mapping[str, object] | None = None,
    constraint_epsilon_a: float | None = None,
) -> list[str]:
    """Validate a ``pes2ts_rp_relax_evidence_v1`` payload.

    Checks: required keys, request SHA binding, finite numbers, same-frame
    consistency (energy/gradient/xyz must belong to the same final frame —
    signalled by ``frame_id`` equality), frozen-atom constraint integrity in
    the *raw* frame (when a request is given), and that ``status`` is not
    ``CONVERGED`` unless both SCF and optimization convergence are true.
    ``exit 0`` is never sufficient: a backend that reports ``CONVERGED`` with
    ``opt_converged=False`` is rejected.
    """
    issues: list[str] = []
    missing = sorted(REQUIRED_EVIDENCE_KEYS - set(evidence))
    if missing:
        return [f"missing keys: {missing}"]
    if evidence["schema_version"] != EVIDENCE_SCHEMA_VERSION:
        issues.append("schema_version mismatch")
    if evidence["kind"] not in ("real", "fake"):
        issues.append(f"kind {evidence['kind']!r} must be 'real' or 'fake'")
    status = evidence["status"]
    if status not in EVIDENCE_STATUSES:
        issues.append(f"status {status!r} unknown")
    if status == "CONVERGED" and not (evidence["scf_converged"] and evidence["opt_converged"]):
        issues.append("CONVERGED requires scf_converged and opt_converged")
    if status == "MAXITER_SOFT" and not evidence["scf_converged"]:
        issues.append("MAXITER_SOFT requires scf_converged")
    for key in ("cpu_seconds", "wall_seconds"):
        value = evidence[key]
        if value is None:
            # Missing cost is allowed only on a failed step with a typed error.
            if status in ("CONVERGED", "MAXITER_SOFT") or evidence["error"] is None:
                issues.append(f"{key} missing on a usable/unsigned step")
        elif not isinstance(value, (int, float)) or not np.isfinite(value):
            issues.append(f"{key} must be a finite number")
    for key in ("n_energy_eval", "n_gradient_eval", "n_iterations"):
        if not isinstance(evidence[key], int) or evidence[key] < 0:  # type: ignore[arg-type]
            issues.append(f"{key} must be a non-negative int")
    energy = evidence["energy"]
    if energy is not None and not np.isfinite(energy):
        issues.append("energy non-finite")
    xyz = None if evidence["xyz"] is None else np.asarray(evidence["xyz"], dtype=np.float64)
    xyz_ok = status in ("CONVERGED", "MAXITER_SOFT")
    if xyz_ok and (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz))):
        issues.append("xyz shape/non-finite on a usable status")
        xyz = None
    if xyz is not None and xyz_ok:
        if evidence["gradient_available"]:
            grad = np.asarray(evidence["gradient"], dtype=np.float64)
            if grad.shape != xyz.shape or not np.all(np.isfinite(grad)):
                issues.append("gradient shape/non-finite while gradient_available")
            if evidence.get("gradient_frame_id") != evidence.get("energy_frame_id"):
                issues.append("gradient and energy are not from the same frame")
        elif evidence["gradient"] is not None:
            issues.append("gradient present but gradient_available=False")
    if request is not None and xyz is not None:
        src = request["source"]
        proposed = np.asarray(src["xyz"], dtype=np.float64)  # type: ignore[index]
        if xyz.shape != proposed.shape:
            issues.append("xyz shape differs from request")
        else:
            eps = constraint_epsilon_a or float(request["limits"]["constraint_epsilon_a"])  # type: ignore[index]
            active = list(request["active_atoms"])  # type: ignore[index]
            if active and np.max(np.abs(xyz[active] - proposed[active])) >= eps:
                issues.append("frozen active atoms moved beyond epsilon (raw frame)")
            if request["request_sha256"] != evidence["request_sha256"]:
                issues.append("request_sha256 does not bind this request")
    err = evidence["error"]
    if err is not None and (not isinstance(err, Mapping) or not {"stage", "code", "detail", "source"}
                            <= set(err)):
        issues.append("error must carry {stage,code,detail,source}")
    return issues


@dataclass(frozen=True, slots=True)
class RelaxOutcome:
    """Backend return value: evidence payload + its SHA + list of attempts."""

    evidence: dict[str, object]
    evidence_sha256: str
    attempts: tuple[dict[str, object], ...]


class RelaxBackendError(RuntimeError):
    """Typed backend failure (launch/infrastructure), not a chemistry result."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@runtime_checkable
class RelaxBackend(Protocol):
    """Execution boundary of ``relax_step`` (frozen protocol).

    ``submit`` takes a validated ``pes2ts_rp_relax_request_v1`` mapping and
    returns a ``RelaxOutcome`` whose ``evidence`` is a
    ``pes2ts_rp_relax_evidence_v1`` payload.  Backends never clamp actions,
    never invent costs (missing -> ``None`` + ``error``), and never map a
    zero exit code to ``CONVERGED``.
    """

    name: str
    kind: Literal["real", "fake"]

    def submit(self, request: Mapping[str, object]) -> RelaxOutcome: ...


def check_backend(request: Mapping[str, object], backend: RelaxBackend,
                  *, allow_fake: bool) -> None:
    """Validate the request and refuse fake backends on production paths."""
    issues = validate_relax_request(request)
    if issues:
        raise RPRecordError("REQUEST_INVALID", "; ".join(issues))
    if backend.kind == "fake" and not allow_fake:
        raise RelaxBackendError("FAKE_BACKEND_IN_PRODUCTION", backend.name)


__all__ = [
    "EVIDENCE_SCHEMA_VERSION",
    "EVIDENCE_STATUSES",
    "REQUEST_SCHEMA_VERSION",
    "RPPhysicsConfigV1",
    "RelaxBackend",
    "RelaxBackendError",
    "RelaxOutcome",
    "atom_order_sha256",
    "build_relax_request",
    "check_backend",
    "validate_relax_evidence_v1",
    "validate_relax_request",
]
