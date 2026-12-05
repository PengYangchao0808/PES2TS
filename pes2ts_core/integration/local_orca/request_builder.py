"""ORCA 6.1.1 input compilation for ``pes2ts_rp_relax_request_v1`` (real backend).

Verified against the local binary (2026-12-03 smoke, ORCA 6.1.1 in WSL):

* method keyword ``! GFN2-XTB`` (ORCA runs xTB 6.7.1 through ``otool_xtb``);
* ``! EnGrad Opt LooseOpt`` writes ``<base>.engrad`` (final E, gradient and
  Bohr coordinates) after the optimization;
* ``%geom MaxIter <n>`` and Cartesian freezing ``{ C <i> C }`` per atom --
  ORCA is 0-based; the frozen atoms are the request's ``active_atoms``
  (the positions the policy moved; everything else relaxes);
* charge/multiplicity from ``request["source"]``.

No process is started here (only ``runner.py`` may do that).  No torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from pes2ts_core.contracts.rp_relax import validate_relax_request

ORCA_ENGINE: Final[str] = "orca"
ORCA_VERSION: Final[str] = "6.1.1"
JOB_BASENAME: Final[str] = "job"
#: method name (as in the request) -> ORCA simple keyword.  Only GFN2-xTB is probed.
METHOD_KEYWORDS: Final[dict[str, str]] = {"GFN2-xTB": "GFN2-XTB"}
OPT_LEVEL_KEYWORDS: Final[dict[str, str]] = {
    "LooseOpt": "LooseOpt", "NormalOpt": "NormalOpt", "TightOpt": "TightOpt",
}
#: Threads are pinned to 1 by the frozen RPPhysicsConfigV1 (threads == 1).
THREAD_ENV: Final[dict[str, str]] = {
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    "ORCA_NUM_THREADS": "1",
}
#: Files fetched from the scratch dir after a run (kept outputs / parser inputs).
RESULT_FILES: Final[tuple[str, ...]] = (
    "job.inp", "job.out", "job.engrad", "job.xyz", "job_trj.xyz", "job.property.txt",
    "job.cpu", "job.exit", "job.pgid",
)


class OrcaRequestError(ValueError):
    """Typed rejection of an unusable relax request (never a chemistry result)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def method_keyword(method: str) -> str:
    key = method.strip()
    if key not in METHOD_KEYWORDS:
        raise OrcaRequestError("METHOD_UNSUPPORTED", f"method {method!r} has no probed ORCA keyword")
    return METHOD_KEYWORDS[key]


def opt_level_keyword(opt_level: str) -> str:
    if opt_level not in OPT_LEVEL_KEYWORDS:
        raise OrcaRequestError("OPT_LEVEL_UNSUPPORTED", f"opt_level {opt_level!r} unknown")
    return OPT_LEVEL_KEYWORDS[opt_level]


def constraint_block(active_atoms: list[int] | tuple[int, ...], *, maxiter: int | None = None) -> str:
    """``%geom`` block: optional ``MaxIter`` + one Cartesian freeze ``{ C i C }`` per frozen atom."""
    lines = ["%geom"]
    if maxiter is not None:
        lines.append(f"  MaxIter {int(maxiter)}")
    lines.append("  Constraints")
    lines.extend(f"    {{ C {int(i)} C }}" for i in sorted(set(int(a) for a in active_atoms)))
    lines.extend(["  end", "end"])
    return "\n".join(lines)


def geometry_block(atomic_numbers: list[int], xyz: list[list[float]], charge: int,
                   multiplicity: int) -> str:
    rows = [f"* xyz {int(charge)} {int(multiplicity)}"]
    for z, (x, y, zc) in zip(atomic_numbers, xyz, strict=True):
        rows.append(f"{int(z):>3d} {float(x):.8f} {float(y):.8f} {float(zc):.8f}")
    rows.append("*")
    return "\n".join(rows)


def build_orca_input(request: Mapping[str, Any]) -> str:
    """Compile a validated ``pes2ts_rp_relax_request_v1`` into an ORCA input deck."""
    issues = validate_relax_request(request)
    if issues:
        raise OrcaRequestError("REQUEST_INVALID", "; ".join(issues))
    method = request["method"]
    source = request["source"]
    opt_level = method["opt_level"]  # type: ignore[index]
    keyword = method_keyword(str(method["method"]))  # type: ignore[index]
    maxiter = int(method["maxiter"])  # type: ignore[index]
    lines = [
        f"! {keyword} EnGrad Opt {opt_level_keyword(str(opt_level))}",
        "%pal nprocs 1 end",
        "%maxcore 1000",
        constraint_block(list(request["active_atoms"]), maxiter=maxiter),  # type: ignore[arg-type]
    ]
    geom = geometry_block([int(z) for z in source["atomic_numbers"]],  # type: ignore[index]
                          source["xyz"], int(source["charge"]), int(source["multiplicity"]))  # type: ignore[index]
    return "\n".join([*lines, geom, ""])


def scratch_dirname(request: Mapping[str, Any]) -> str:
    """Filesystem-safe scratch name: request SHA prefix + attempt id (no ':' from ids)."""
    return f"{str(request['request_sha256'])[:16]}_a{int(request['attempt_id'])}"


def safe_windows_relpath(request: Mapping[str, Any]) -> str:
    """Repo-side evidence directory name for kept outputs (same identity as the scratch)."""
    return scratch_dirname(request)


__all__ = [
    "JOB_BASENAME",
    "METHOD_KEYWORDS",
    "OPT_LEVEL_KEYWORDS",
    "ORCA_ENGINE",
    "ORCA_VERSION",
    "RESULT_FILES",
    "THREAD_ENV",
    "OrcaRequestError",
    "build_orca_input",
    "constraint_block",
    "geometry_block",
    "method_keyword",
    "opt_level_keyword",
    "safe_windows_relpath",
    "scratch_dirname",
]
