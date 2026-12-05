"""Evidence builder/validator and the real ``LocalOrcaRelaxBackend``.

``build_evidence`` turns a :class:`ParsedOrcaRun` into a
``pes2ts_rp_relax_evidence_v1`` payload (``kind="real"``, ``engine="orca"``,
``method=<actual keyword>``, ``physics_version="local_orca_6_1_1_gfn2xtb_v1"``)
with ``error={stage, code, detail, source:"orca"}`` on failures and measured
``wall_seconds`` (``time.monotonic`` in the runner) / ``cpu_seconds``
(``/usr/bin/time`` user+sys, else the ORCA module-time sum, flagged in
``cpu_source``).  ``validate_evidence`` runs ``validate_relax_evidence_v1``
plus the raw-frame constraint check (L-infinity displacement of the frozen
``active_atoms`` vs ``request.source.xyz`` < epsilon), finiteness and the
same-frame E/g/XYZ check.  The backend keeps outputs only for failed steps
or the sampled keep fraction and copies them to a repo-side evidence dir.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from pes2ts_core.contracts.rp_records import canonical_sha256
from pes2ts_core.contracts.rp_relax import (
    EVIDENCE_SCHEMA_VERSION,
    RelaxBackendError,
    RelaxOutcome,
    validate_relax_evidence_v1,
    validate_relax_request,
)
from pes2ts_core.integration.local_orca.parser import ParsedOrcaRun, parse_orca_output
from pes2ts_core.integration.local_orca.request_builder import (
    JOB_BASENAME,
    ORCA_VERSION,
    build_orca_input,
    method_keyword,
    scratch_dirname,
)
from pes2ts_core.integration.local_orca.runner import (
    Launcher,
    OrcaSemaphore,
    RawRun,
    default_launcher,
    launch_summary,
)

BACKEND_NAME: Final[str] = "local_orca_6_1_1"
PHYSICS_VERSION: Final[str] = "local_orca_6_1_1_gfn2xtb_v1"


def _error(stage: str, code: str, detail: str, source: str = "orca") -> dict[str, str]:
    return {"stage": stage, "code": code, "detail": detail[:500], "source": source}


def build_evidence(parsed: ParsedOrcaRun, request: Mapping[str, Any], *, wall_seconds: float,
                   cpu_seconds: float | None, cpu_source: str,
                   raw: RawRun | None = None) -> dict[str, Any]:
    """Assemble the ``pes2ts_rp_relax_evidence_v1`` payload for one attempt."""
    method = str(request["method"]["method"])  # type: ignore[index]
    status = parsed.status
    usable = status in ("CONVERGED", "MAXITER_SOFT")
    error = parsed.error
    if raw is not None and raw.error and not usable:
        error = error or raw.error
    if usable and cpu_seconds is None:
        error = _error("cost", "CPU_MISSING", "cpu_seconds unavailable on a usable step")
    xyz = parsed.xyz.tolist() if (usable and parsed.xyz is not None) else None
    energy = float(parsed.energy) if (usable and parsed.energy is not None) else None
    gradient = parsed.gradient.tolist() if (usable and parsed.gradient is not None) else None
    charges = None if parsed.charges is None or not usable else parsed.charges.tolist()
    wbo = None if parsed.wbo is None or not usable else parsed.wbo
    evidence: dict[str, Any] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "kind": "real",
        "request_sha256": request["request_sha256"],
        "engine": "orca",
        "method": method_keyword(method),
        "status": status,
        "xyz": xyz,
        "energy": energy,
        "gradient": gradient,
        "energy_frame_id": "final" if energy is not None else None,
        "gradient_frame_id": "final" if gradient is not None else None,
        "gradient_available": gradient is not None,
        "charge_available": charges is not None,
        "wbo_available": wbo is not None,
        "opt_converged": bool(parsed.opt_converged),
        "scf_converged": bool(parsed.scf_converged),
        "n_energy_eval": int(parsed.n_energy_eval),
        "n_gradient_eval": int(parsed.n_gradient_eval),
        "n_iterations": int(parsed.n_iterations),
        "cpu_seconds": cpu_seconds,
        "wall_seconds": float(wall_seconds),
        "attempt_id": int(request["attempt_id"]),  # type: ignore[arg-type]
        "parent_attempt_id": request["parent"]["attempt_id"],  # type: ignore[index]
        "error": error,
        "physics_version": PHYSICS_VERSION,
        "partial_charge": charges,
        "partial_charge_mask": None if charges is None else [True] * len(charges),
        "wiberg": None if wbo is None else canonical_sha256({"wbo": wbo}),
        "wbo_table": wbo,
        "cpu_source": cpu_source,
        "orca_version": ORCA_VERSION,
        "same_frame": bool(parsed.same_frame),
        "frame_source": parsed.diagnostics.get("frame_source"),
        "engrad_coords_stale": bool(parsed.diagnostics.get("engrad_coords_stale", False)),
        "frame_max_dev_a": parsed.frame_max_dev_a,
        "labels": list(parsed.labels) if usable else None,
    }
    if raw is not None:
        evidence["launch"] = launch_summary(raw)
    # Explicit ORCA state fields (owner ruling 2026-12-05): convergence is never
    # inferred from the exit banner alone.
    frozen_drift = None
    if parsed.xyz is not None:
        frozen_drift = float(np.max(np.abs(parsed.xyz[list(request["active_atoms"])]  # type: ignore[index]
                                               - np.asarray(request["source"]["xyz"], dtype=np.float64)[  # type: ignore[index]
                                                   list(request["active_atoms"])])))  # type: ignore[index]
    evidence.update({
        "process_exit_ok": bool(parsed.process_exit_ok),
        "electronic_converged": bool(parsed.scf_converged),
        "geometry_converged": bool(parsed.opt_converged),
        "maxiter_reached": bool(parsed.maxiter_reached),
        "constraint_satisfied": None if frozen_drift is None
        else bool(frozen_drift < float(request["limits"]["constraint_epsilon_a"])),  # type: ignore[index]
        "frozen_drift_a": None if frozen_drift is None or not np.isfinite(frozen_drift) else frozen_drift,
    })
    return evidence


def validate_evidence(evidence: Mapping[str, Any], request: Mapping[str, Any],
                      *, constraint_epsilon_a: float) -> list[str]:
    """Contract validation + raw-frame constraint + finiteness + same-frame check."""
    issues = list(validate_relax_evidence_v1(evidence, request=request,
                                             constraint_epsilon_a=constraint_epsilon_a))
    xyz = evidence.get("xyz")
    if xyz is not None and evidence.get("status") in ("CONVERGED", "MAXITER_SOFT"):
        raw = np.asarray(xyz, dtype=np.float64)
        proposed = np.asarray(request["source"]["xyz"], dtype=np.float64)  # type: ignore[index]
        active = list(request["active_atoms"])  # type: ignore[index]
        if active and raw.shape == proposed.shape:
            dev = float(np.max(np.abs(raw[active] - proposed[active])))
            if not np.isfinite(dev):
                issues.append("raw frame is non-finite")
            elif dev >= constraint_epsilon_a:
                issues.append(f"frozen active atoms moved {dev:.2e} Å (raw frame) >= epsilon")
        grad = evidence.get("gradient")
        if evidence.get("gradient_available") and grad is not None:
            g = np.asarray(grad, dtype=np.float64)
            if g.shape != raw.shape or not np.all(np.isfinite(g)):
                issues.append("gradient is not finite / not [N,3]")
        if evidence.get("energy") is not None and not np.isfinite(evidence["energy"]):
            issues.append("energy is not finite")
        if evidence.get("energy_frame_id") != evidence.get("gradient_frame_id"):
            issues.append("energy and gradient are not from the same frame")
    if evidence.get("kind") != "real" or evidence.get("engine") != "orca":
        issues.append("evidence is not a real ORCA record")
    return issues


class LocalOrcaRelaxBackend:
    """Real ``RelaxBackend`` running ORCA 6.1.1 GFN2-xTB constrained relaxations locally."""

    name = BACKEND_NAME
    kind = "real"

    def __init__(self, *, launcher: Launcher | None = None, max_workers: int = 4,
                 evidence_dir: str | Path | None = None, keep_fraction: float = 0.0,
                 seed: int = 0) -> None:
        self.launcher = launcher or default_launcher()
        self.semaphore = OrcaSemaphore(max_workers)
        self.evidence_dir = None if evidence_dir is None else Path(evidence_dir)
        if not 0.0 <= keep_fraction <= 1.0:
            raise RelaxBackendError("KEEP_FRACTION_INVALID", f"keep_fraction {keep_fraction!r}")
        self.keep_fraction = float(keep_fraction)
        self._rng = random.Random(seed)
        self.submitted: list[str] = []

    def available(self) -> bool:
        return self.launcher.available()

    def submit(self, request: Mapping[str, Any]) -> RelaxOutcome:
        issues = validate_relax_request(request)
        if issues:
            raise RelaxBackendError("REQUEST_INVALID", "; ".join(issues))
        if not self.launcher.available():
            raise RelaxBackendError("ORCA_UNAVAILABLE", f"launcher {self.launcher.name} cannot run ORCA")
        inp = build_orca_input(request)
        timeout = float(request["limits"]["wall_timeout_s"])  # type: ignore[index]
        scratch = scratch_dirname(request)
        with self.semaphore:
            raw = self.launcher.run(scratch, inp, timeout_s=timeout)
        self.submitted.append(scratch)
        job = JOB_BASENAME
        files = raw.files
        # Native launcher captures stdout in ``raw.stdout`` (no job.out file);
        # the WSL launcher redirects to job.out.  Integrator fix 2026-12-03.
        out_text = files.get(f"{job}.out", b"").decode("utf-8", "replace") or raw.stdout
        parsed = parse_orca_output(
            out_text,
            engrad=files.get(f"{job}.engrad", b"").decode("utf-8", "replace") or None,
            xyz=files.get(f"{job}.xyz", b"").decode("utf-8", "replace") or None,
            trj=files.get(f"{job}_trj.xyz", b"").decode("utf-8", "replace") or None,
            property_text=files.get(f"{job}.property.txt", b"").decode("utf-8", "replace") or None,
            exit_code=int(files.get(f"{job}.exit", b"0").decode().strip() or 0)
            if f"{job}.exit" in files else raw.exit_code,
            timed_out=raw.timed_out)
        cpu, cpu_source = raw.cpu_seconds, "/usr/bin/time user+sys"
        if cpu is None and parsed.orca_cpu_proxy_seconds is not None:
            cpu, cpu_source = parsed.orca_cpu_proxy_seconds, "ORCA 'Sum of individual times'"
        evidence = build_evidence(parsed, request, wall_seconds=raw.wall_seconds, cpu_seconds=cpu,
                                  cpu_source=cpu_source, raw=raw)
        self._keep(request, raw, evidence)
        return RelaxOutcome(evidence=evidence, evidence_sha256=canonical_sha256(evidence),
                            attempts=(dict(evidence),))

    def _keep(self, request: Mapping[str, Any], raw: RawRun, evidence: Mapping[str, Any]) -> None:
        if self.evidence_dir is None:
            return
        mode = str(request["limits"]["keep_output"])  # type: ignore[index]
        failed = evidence.get("status") not in ("CONVERGED", "MAXITER_SOFT")
        keep = mode == "always" or (mode == "failure_only" and failed) or \
            (self.keep_fraction > 0.0 and self._rng.random() < self.keep_fraction)
        if not keep:
            return
        target = self.evidence_dir / scratch_dirname(request)
        target.mkdir(parents=True, exist_ok=True)
        for name, payload in raw.files.items():
            (target / name).write_bytes(payload)
        (target / "evidence.json").write_bytes(canonical_json(evidence).encode("utf-8"))


def canonical_json(payload: Any) -> str:
    from pes2ts_core.utils.hashing import stable_json_dumps

    return stable_json_dumps(payload)


__all__ = [
    "BACKEND_NAME",
    "PHYSICS_VERSION",
    "LocalOrcaRelaxBackend",
    "build_evidence",
    "canonical_json",
    "validate_evidence",
]
