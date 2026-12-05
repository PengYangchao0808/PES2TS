"""Parser for ORCA 6.1.1 optimization outputs (GFN2-xTB via ``otool_xtb``).

Consumes only text that :mod:`runner` fetched (``job.out``, ``job.engrad``,
``job.xyz``, ``job_trj.xyz``) and produces a :class:`ParsedOrcaRun` -- it
never launches anything.  Rules (verified on real 6.1.1 output, see
``tests/kernel/fixtures/local_orca``):

* final frame: the last *evaluated* ``$Geometry`` block of ``job.property.txt``
  (authoritative geometry<->energy binding) > ``job.xyz`` > last ``_trj.xyz``
  frame > last ``CARTESIAN COORDINATES (ANGSTROEM)`` block.  On the
  unconverged exit path ORCA's ``.engrad`` carries the predicted, unevaluated
  step coordinates next to the last evaluated E/g (``engrad_coords_stale``);
  on a converged run the engrad coordinates match the final frame (1e-5 Å);
* energy/gradient: ``.engrad`` (energy line, ``3N`` gradient lines in Eh/bohr)
  cross-checked against the property-file energy; fallback: the last
  ``CARTESIAN GRADIENT`` block + last ``FINAL SINGLE POINT ENERGY``;
* ``opt_converged`` only from ``THE OPTIMIZATION HAS CONVERGED``;
  ``scf_converged`` false on any SCF/SCC failure marker, true only when the
  run terminated normally or produced a final single point energy;
* counts: ``|Geometry convergence|`` tables, ``FINAL SINGLE POINT ENERGY`` and
  ``CARTESIAN GRADIENT`` occurrences;
* ``TOTAL RUN TIME`` (wall, ORCA) and ``Sum of individual times`` (cpu proxy).

Exit code 0 is never mapped to ``CONVERGED``; status is decided here from the
text alone and re-validated by :mod:`validator`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from pes2ts_core.contracts.rp_relax import EVIDENCE_STATUSES
from pes2ts_core.integration.local_orca.orca_files import (
    _NUM,
    _read_xyz_block,
    parse_engrad,
    parse_orca_xyz,
    parse_property,
)

BOHR_PER_ANGSTROM: Final[float] = 0.529177210903
SAME_FRAME_TOL_A: Final[float] = 1e-5

_OPT_CONVERGED: Final[str] = "THE OPTIMIZATION HAS CONVERGED"
_OPT_UNCONVERGED: Final[tuple[str, ...]] = (
    "The optimization has not yet converged", "HAD TOO MANY OPTIMIZATION CYCLES",
    "The optimization has not converged",
)
_SCF_FAILED: Final[tuple[str, ...]] = (
    "SCF NOT CONVERGED", "SCF FAILED", "SCF convergence problems", "SCC not converged",
    "scc not converged", "SCF DOES NOT CONVERGE", "NOT CONVERGED! SCF",
)
_GEOMETRY_FAILED: Final[tuple[str, ...]] = (
    "atoms too close", "Atoms too close", "too close together", "catastrophic",
)
_INPUT_FAILED: Final[tuple[str, ...]] = (
    "UNRECOGNIZED OR DUPLICATED KEYWORD", "INPUT ERROR", "Error in [GEOM] block",
    "Unknown identifier in", "Expecting C(onstraint)", "expecting closing bracket",
    "UNRECOGNIZED KEYWORD", "This program requires the name of a parameterfile",
    "Error in multiplicity", "wrong number of electrons",
)
_NORMAL: Final[str] = "ORCA TERMINATED NORMALLY"



def _last_cartesian_block(out: str) -> tuple[np.ndarray | None, list[str], int]:
    idx = out.rfind("CARTESIAN COORDINATES (ANGSTROEM)")
    if idx < 0:
        return None, [], 0
    return _read_xyz_block(out[idx:].splitlines(), 2)  # header + dashes


def _cartesian_gradient_blocks(out: str) -> list[np.ndarray]:
    """All ``CARTESIAN GRADIENT`` blocks (rows ``i label : x y z``)."""
    blocks: list[np.ndarray] = []
    for m in re.finditer(r"^CARTESIAN GRADIENT[ \t]*$", out, flags=re.M):
        rows: list[list[float]] = []
        for ln in out[m.end():].splitlines()[1:]:
            parts = ln.split()
            if not parts or set(parts[0]) <= {"-"}:  # separator line
                continue
            if len(parts) < 4 or ":" not in parts[:4]:
                break
            try:
                rows.append([float(v) for v in parts[-3:]])
            except ValueError:
                break
        if rows:
            blocks.append(np.asarray(rows, dtype=np.float64))
    return blocks


def _parse_run_time(out: str) -> float | None:
    m = re.search(r"TOTAL RUN TIME:\s*(\d+) days (\d+) hours (\d+) minutes (\d+) seconds (\d+) msec", out)
    if not m:
        return None
    d, h, mi, s, ms = (int(g) for g in m.groups())
    return d * 86400.0 + h * 3600.0 + mi * 60.0 + s + ms / 1000.0


def _parse_sum_times(out: str) -> float | None:
    m = re.search(r"Sum of individual times\s*\.*\s*([-+]?\d+\.\d+)\s*sec", out)
    return float(m.group(1)) if m else None


def _parse_charges(out: str) -> np.ndarray | None:
    idx = out.rfind("MULLIKEN ATOMIC CHARGES")
    if idx < 0:
        return None
    charges: list[float] = []
    for ln in out[idx:].splitlines()[2:]:
        m = re.match(rf"\s*\d+\s+\S+\s*:\s*({_NUM})", ln)
        if not m:
            if charges:
                break
            continue
        charges.append(float(m.group(1)))
    return np.asarray(charges, dtype=np.float64) if charges else None


def _parse_wbo(out: str) -> dict[str, float] | None:
    idx = max(out.rfind("WIBERG LOEWDIN BOND INDICES"), out.rfind("WIBERG BOND INDICES"))
    if idx < 0:
        return None
    table: dict[str, float] = {}
    for ln in out[idx:].splitlines()[2:]:
        m = re.match(rf"\s*\d+\(\s*\S+\s*\)\s*-\s*\d+\(\s*\S+\s*\)\s*:\s*({_NUM})", ln)
        if not m:
            if table:
                break
            continue
        a, b = re.findall(r"(\d+)\(", ln)[:2]
        table[f"{a}-{b}"] = float(m.group(1))
    return table or None


@dataclass
class ParsedOrcaRun:
    status: str
    xyz: np.ndarray | None
    labels: list[str]
    energy: float | None
    gradient: np.ndarray | None
    opt_converged: bool
    scf_converged: bool
    n_energy_eval: int
    n_gradient_eval: int
    n_iterations: int
    orca_wall_seconds: float | None
    orca_cpu_proxy_seconds: float | None
    charges: np.ndarray | None
    wbo: dict[str, float] | None
    same_frame: bool
    frame_max_dev_a: float | None
    error: dict[str, str] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    #: Explicit ORCA state fields (never inferred from "TERMINATED NORMALLY" alone).
    process_exit_ok: bool = False       # exit code 0 AND the normal-termination banner
    maxiter_reached: bool = False       # the optimizer stopped on MaxIter, not on convergence


def parse_orca_output(out: str, *, engrad: str | None = None, xyz: str | None = None,
                      trj: str | None = None, property_text: str | None = None,
                      exit_code: int | None = None, timed_out: bool = False) -> ParsedOrcaRun:
    """Decide the status of one ORCA run from its text (exit code never suffices)."""
    error: dict[str, str] | None = None
    status = "CONVERGED"

    def fail(stage: str, code: str, detail: str) -> None:
        """Record a typed failure; the status is the code when it is a contract status, else PARSER_FAIL."""
        nonlocal error, status
        error = {"stage": stage, "code": code, "detail": detail, "source": "orca"}
        status = code if code in EVIDENCE_STATUSES else "PARSER_FAIL"

    coords: np.ndarray | None = None
    labels: list[str] = []
    energy = gradient = None
    if xyz:
        try:
            coords, labels, energy = parse_orca_xyz(xyz)
        except ValueError:
            coords = None
    if coords is None and trj:
        frames = [int(m.group(1)) for m in re.finditer(r"^\s*(\d+)\s*$", trj, flags=re.M)]
        if frames:
            last = trj.rfind(f"\n{frames[-1]}\n")
            try:
                coords, labels, _ = parse_orca_xyz(trj[last + 1:])
            except ValueError:
                coords = None
    if coords is None:
        coords, labels, _ = _last_cartesian_block(out)
    en = None
    if engrad:
        try:
            en = parse_engrad(engrad)
        except ValueError as exc:
            fail("parser", "ENGRAD_MALFORMED", str(exc))
    opt_converged = _OPT_CONVERGED in out
    # Authoritative same-frame binding: the last *evaluated* geometry in job.property.txt.
    # On the unconverged exit path ORCA's .engrad pairs the last evaluated E/g with the
    # predicted (unevaluated) step coordinates, and job.xyz holds the initial frame -- the
    # property file is what binds energy and geometry (verified on ORCA 6.1.1 fixtures).
    prop_frames = parse_property(property_text) if property_text else []
    evaluated = [f for f in prop_frames if f["energy"] is not None and f["xyz_bohr"] is not None]
    final_frame = evaluated[-1] if evaluated else None
    same_frame: bool = True
    dev: float | None = None
    frame_source = None
    if final_frame is not None:
        coords = final_frame["xyz_bohr"] * BOHR_PER_ANGSTROM
        energy = float(final_frame["energy"])
        frame_source = f"job.property.txt:GeometryIndex {final_frame['index']}"
    en = None
    if engrad:
        try:
            en = parse_engrad(engrad)
        except ValueError as exc:
            fail("parser", "ENGRAD_MALFORMED", str(exc))
    engrad_coords_stale = False
    if en is not None:
        if energy is not None and abs(en["energy"] - energy) > 1e-9:
            fail("parser", "FRAME_MISMATCH",
                 f"engrad energy {en['energy']:.9f} != last evaluated energy {energy:.9f}")
        energy, gradient = en["energy"], en["gradient"]
        if coords is not None and coords.shape == en["xyz_bohr"].shape:
            dev = float(np.max(np.abs(en["xyz_bohr"] * BOHR_PER_ANGSTROM - coords)))
            same_frame = dev < SAME_FRAME_TOL_A
            if not same_frame:
                if final_frame is not None and not opt_converged:
                    engrad_coords_stale = True  # predicted step; E/g still belong to the last evaluation
                else:
                    fail("parser", "FRAME_MISMATCH", f"engrad coordinates differ from final xyz by {dev:.2e} Å")
    if energy is None:
        energies = re.findall(rf"^FINAL SINGLE POINT ENERGY\s+({_NUM})", out, flags=re.M)
        energy = float(energies[-1]) if energies else None
    grad_blocks = _cartesian_gradient_blocks(out)
    if gradient is None and grad_blocks:
        gradient = grad_blocks[-1]
    scf_failed = any(marker in out for marker in _SCF_FAILED)
    scf_converged = (not scf_failed) and (_NORMAL in out or bool(re.search(r"^FINAL SINGLE POINT ENERGY", out, flags=re.M)))
    n_iter = out.count("|Geometry convergence|")
    n_energy = len(re.findall(r"^FINAL SINGLE POINT ENERGY", out, flags=re.M))
    n_grad = len(grad_blocks)
    orca_wall, cpu_proxy = _parse_run_time(out), _parse_sum_times(out)
    charges, wbo = _parse_charges(out), _parse_wbo(out)
    hit = next((m for m in _GEOMETRY_FAILED if m in out), None)
    scf_hit = next((m for m in _SCF_FAILED if m in out), None)
    input_hit = next((m for m in _INPUT_FAILED if m in out), None)
    unconverged_marker = any(m in out for m in _OPT_UNCONVERGED)

    if timed_out:
        fail("runtime", "TIMEOUT", "wall budget exceeded")
    elif error is not None:
        pass  # keep the first typed parser/frame failure
    elif input_hit:
        fail("input", "PARSER_FAIL", f"ORCA input rejected: '{input_hit}'")
    elif hit:
        fail("geometry", "GEOMETRY_FAIL", f"ORCA reported '{hit}'")
    elif scf_hit:
        fail("scf", "SCF_FAIL", f"ORCA reported '{scf_hit}'")
    elif coords is None or energy is None or gradient is None:
        fail("parser", "PARSER_FAIL", "missing final frame, energy or gradient")
    elif gradient.shape != coords.shape:
        fail("parser", "PARSER_FAIL", f"gradient shape {gradient.shape} != xyz shape {coords.shape}")
    elif exit_code not in (None, 0) and _NORMAL not in out:
        fail("runtime", "PARSER_FAIL", f"ORCA exited with code {exit_code} without a typed error")
    elif not opt_converged:
        if unconverged_marker:
            status = "MAXITER_SOFT"
            if not scf_converged:
                fail("scf", "SCF_FAIL", "unconverged optimization with unconverged SCF")
        else:
            fail("parser", "PARSER_FAIL", "no convergence information in output")
    elif not (scf_converged and same_frame):
        fail("scf" if not scf_converged else "parser",
             "SCF_FAIL" if not scf_converged else "PARSER_FAIL", "converged flag without valid SCF/frame")
    return ParsedOrcaRun(status, coords, labels, energy, gradient, opt_converged, scf_converged,
                         n_energy, n_grad, n_iter, orca_wall, cpu_proxy, charges, wbo, same_frame, dev,
                         error, {"opt_unconverged_marker": unconverged_marker, "exit_code": exit_code,
                                 "frame_source": frame_source, "engrad_coords_stale": engrad_coords_stale},
                         process_exit_ok=(exit_code in (None, 0) and _NORMAL in out),
                         maxiter_reached=bool(unconverged_marker and not opt_converged))


__all__ = [
    "BOHR_PER_ANGSTROM",
    "SAME_FRAME_TOL_A",
    "ParsedOrcaRun",
    "parse_engrad",
    "parse_orca_output",
    "parse_orca_xyz",
    "parse_property",
]
