"""Deterministic fake ``RelaxBackend`` for V7.0 tests (kind="fake").

The fake reproduces the *shape* of the local ORCA evidence contract with a
closed-form harmonic reduced PES so that L1–L5 tests can run without ORCA:

    E(x, y) = 0.5 * k * ||(x, y) - target||^2 ,   grad = k * ((x, y) - target)

* active atoms (``request["active_atoms"]``) are frozen exactly in the raw
  frame (constraint integrity holds by construction);
* environment atoms are moved toward ``target`` by ``1 - residual``;
* a scripted fault sequence injects every status of contract §5.1.

It must never be used on a production path (``check_backend`` refuses it).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Final

import numpy as np

from pes2ts_core.contracts.rp_records import canonical_sha256
from pes2ts_core.contracts.rp_relax import (
    EVIDENCE_SCHEMA_VERSION,
    RelaxBackend,
    RelaxOutcome,
    validate_relax_request,
)

FAKE_PHYSICS_VERSION: Final[str] = "fake_harmonic_v1"
BOHR_PER_ANGSTROM: Final[float] = 1.889726125


def harmonic_energy_gradient(
    xyz: np.ndarray, target: np.ndarray, k: float = 1.0
) -> tuple[float, np.ndarray]:
    """Return ``(E [Hartree], grad [Hartree/Bohr])`` of the harmonic model."""
    delta = np.asarray(xyz, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    energy = 0.5 * k * float(np.sum(delta * delta))
    grad = k * delta / BOHR_PER_ANGSTROM
    return energy, grad


class FakeRelaxBackend:
    """Scriptable fake backend; ``kind`` is always ``"fake"``."""

    kind = "fake"

    def __init__(
        self,
        *,
        target_xyz: np.ndarray,
        script: Sequence[str | None] = (),
        residual: float = 0.05,
        k: float = 1.0,
        name: str = "fake_harmonic",
        seconds_per_atom: float = 0.002,
    ) -> None:
        self.target_xyz = np.asarray(target_xyz, dtype=np.float64)
        self._script = list(script)
        self._calls = 0
        self.residual = float(residual)
        self.k = float(k)
        self.name = name
        self.seconds_per_atom = float(seconds_per_atom)
        self.submitted: list[dict[str, object]] = []

    @property
    def calls(self) -> int:
        return self._calls

    def _next_status(self) -> str:
        idx = self._calls
        self._calls += 1
        if idx < len(self._script):
            return self._script[idx] or "CONVERGED"
        return "CONVERGED"

    def submit(self, request: dict[str, object]) -> RelaxOutcome:
        issues = validate_relax_request(request)
        if issues:
            raise ValueError(f"invalid relax request: {issues}")
        self.submitted.append(dict(request))
        status = self._next_status()
        source = request["source"]
        z = list(source["atomic_numbers"])  # type: ignore[index]
        proposed = np.asarray(source["xyz"], dtype=np.float64)  # type: ignore[index]
        active = list(request["active_atoms"])  # type: ignore[index]
        n_atoms = len(z)
        wall = max(self.seconds_per_atom * n_atoms, 1e-4)
        cpu = wall
        base: dict[str, object] = {
            "schema_version": EVIDENCE_SCHEMA_VERSION,
            "kind": "fake",
            "request_sha256": request["request_sha256"],
            "engine": "fake",
            "method": "harmonic",
            "status": status,
            "xyz": None,
            "energy": None,
            "gradient": None,
            "energy_frame_id": None,
            "gradient_frame_id": None,
            "gradient_available": False,
            "charge_available": False,
            "wbo_available": False,
            "opt_converged": False,
            "scf_converged": False,
            "n_energy_eval": 0,
            "n_gradient_eval": 0,
            "n_iterations": 0,
            "cpu_seconds": cpu,
            "wall_seconds": wall,
            "attempt_id": request["attempt_id"],
            "parent_attempt_id": None,
            "error": None,
            "physics_version": FAKE_PHYSICS_VERSION,
            "partial_charge": None,
            "partial_charge_mask": None,
            "wiberg": None,
        }
        error = None
        if status in ("CONVERGED", "MAXITER_SOFT"):
            residual = self.residual if status == "CONVERGED" else 0.5
            relaxed = self.target_xyz + residual * (proposed - self.target_xyz)
            if active:
                relaxed[active] = proposed[active]
            energy, grad = harmonic_energy_gradient(relaxed, self.target_xyz, self.k)
            n_iter = 8 if status == "CONVERGED" else int(request["method"]["maxiter"])  # type: ignore[index]
            base.update({
                "xyz": relaxed.tolist(),
                "energy": energy,
                "gradient": grad.tolist(),
                "energy_frame_id": n_iter,
                "gradient_frame_id": n_iter,
                "gradient_available": True,
                "scf_converged": True,
                "opt_converged": status == "CONVERGED",
                "n_energy_eval": n_iter + 1,
                "n_gradient_eval": n_iter + 1,
                "n_iterations": n_iter,
            })
        elif status == "CONSTRAINT_FAIL":
            relaxed = self.target_xyz + self.residual * (proposed - self.target_xyz)
            if active:
                relaxed[active[0]] += 5e-3  # frozen atom drifts -> validator must catch it
            energy, grad = harmonic_energy_gradient(relaxed, self.target_xyz, self.k)
            base.update({"xyz": relaxed.tolist(), "energy": energy, "gradient": grad.tolist(),
                         "energy_frame_id": 1, "gradient_frame_id": 1,
                         "gradient_available": True, "scf_converged": True,
                         "n_energy_eval": 1, "n_gradient_eval": 1, "n_iterations": 1})
            error = {"stage": "constraints", "code": "CONSTRAINT_FAIL",
                     "detail": "active atom moved in raw frame", "source": "fake"}
        else:
            stage = {"SCF_FAIL": "scf", "GEOMETRY_FAIL": "geometry", "TIMEOUT": "runtime",
                     "PARSER_FAIL": "parser", "LAUNCH_FAIL": "launch"}[status]
            detail = {"SCF_FAIL": "SCF not converged", "GEOMETRY_FAIL": "catastrophic overlap",
                      "TIMEOUT": "wall budget exceeded", "PARSER_FAIL": "missing final frame",
                      "LAUNCH_FAIL": "binary not found"}[status]
            error = {"stage": stage, "code": status, "detail": detail, "source": "fake"}
            if status == "SCF_FAIL":
                base.update({"scf_converged": False, "n_energy_eval": 1, "n_iterations": 1})
            if status == "TIMEOUT":
                base.update({"cpu_seconds": None, "wall_seconds": None})
        base["error"] = error
        sha = canonical_sha256(base)
        return RelaxOutcome(evidence=base, evidence_sha256=sha, attempts=(dict(base),))


def monotonic_seconds() -> float:
    """Deterministic-enough wall clock stub (kept for symmetry with the real runner)."""
    return float(time.monotonic())


def assert_fake_protocol(backend: FakeRelaxBackend) -> None:
    """Runtime check that the fake satisfies the ``RelaxBackend`` protocol."""
    if not isinstance(backend, RelaxBackend):
        raise TypeError("FakeRelaxBackend must satisfy RelaxBackend")


__all__ = [
    "BOHR_PER_ANGSTROM",
    "FAKE_PHYSICS_VERSION",
    "FakeRelaxBackend",
    "assert_fake_protocol",
    "harmonic_energy_gradient",
    "monotonic_seconds",
]
