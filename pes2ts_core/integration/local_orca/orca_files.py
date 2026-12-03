"""File-format parsers for ORCA 6.1.1 side files (pure text, no process).

``job.xyz`` / ``_trj.xyz`` frames, the ``.engrad`` file and the authoritative
``job.property.txt`` geometry<->energy binding.  Shared by
:mod:`pes2ts_core.integration.local_orca.parser`.
"""

from __future__ import annotations

import re
from typing import Any, Final

import numpy as np

_NUM: Final[str] = r"[-+]?\d*\.\d+(?:[eEdD][-+]?\d+)?|[-+]?\d+[eEdD][-+]?\d+"


def _read_xyz_block(lines: list[str], start: int) -> tuple[np.ndarray | None, list[str], int]:
    """Parse an ``xyz`` block starting at ``start`` (first coordinate line)."""
    rows: list[list[float]] = []
    labels: list[str] = []
    i = start
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) < 4:
            break
        try:
            rows.append([float(p) for p in parts[1:4]])
        except ValueError:
            break
        labels.append(parts[0])
        i += 1
    if not rows:
        return None, [], i
    return np.asarray(rows, dtype=np.float64), labels, i


def parse_orca_xyz(text: str) -> tuple[np.ndarray, list[str], float | None]:
    """Parse an XYZ file (comment line ``Coordinates from ORCA-job job E <energy>``)."""
    lines = text.splitlines()
    n = int(lines[0].strip())
    comment = lines[1] if len(lines) > 1 else ""
    m = re.search(r"E\s+([-+]?\d+\.\d+)", comment)
    energy = float(m.group(1)) if m else None
    coords, labels, _ = _read_xyz_block(lines, 2)
    if coords is None or coords.shape[0] != n:
        raise ValueError(f"xyz file declares {n} atoms but carries {0 if coords is None else len(coords)}")
    return coords, labels, energy


def parse_engrad(text: str) -> dict[str, Any]:
    """Parse an ORCA ``.engrad`` file (energy Eh, gradient Eh/bohr, coordinates Bohr).

    ORCA 6.1.1 writes ``N`` / energy / ``3N`` gradient lines (no ``3N`` count
    line, unlike the documented format -- tolerated when present) / ``N``
    coordinate rows ``Z x y z``.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    it = iter(lines)
    try:
        n_atoms = int(next(it))
        energy = float(next(it))
        first = next(it)
        if first.isdigit() and int(first) == 3 * n_atoms:
            first = next(it)  # optional gradient-count line
        grad_lines = [first] + [next(it) for _ in range(3 * n_atoms - 1)]
        grad = np.asarray([float(v) for v in grad_lines], dtype=np.float64).reshape(-1, 3)
        coords = np.asarray([[float(v) for v in next(it).split()[:4]][1:] for _ in range(n_atoms)],
                            dtype=np.float64)
    except (StopIteration, ValueError) as exc:
        raise ValueError(f"malformed engrad: {exc}") from exc
    if grad.shape[0] != n_atoms:
        raise ValueError("engrad gradient length does not match atom count")
    return {"energy": energy, "gradient": grad, "xyz_bohr": coords}


def parse_property(text: str) -> list[dict[str, Any]]:
    """Parse ``job.property.txt`` into ``[{index, xyz_bohr, energy, converged}]`` (authoritative
    geometry<->energy binding: each ``$Geometry`` block is followed by its ``$Single_Point_Data``)."""
    frames: list[dict[str, Any]] = []
    for block in re.split(r"(?m)^\$Geometry\s*$", text)[1:]:
        head, _, tail = block.partition("$End")
        try:
            index = int(re.search(r"GeometryIndex\s+(\d+)", head).group(1))
            n_atoms = int(re.search(r"NAtoms\s+\[.*?\]\s+(\d+)", head).group(1))
        except AttributeError:
            continue
        rows = re.findall(rf"^\s*[A-Z][a-z]?\s+({_NUM})\s+({_NUM})\s+({_NUM})\s*$", head, flags=re.M)
        xyz = np.asarray(rows, dtype=np.float64) if len(rows) == n_atoms else None
        energy, converged = None, None
        sp = re.search(r"\$Single_Point_Data\s*\n(.*?)\$End", tail, flags=re.S)
        if sp:
            m = re.search(r"FinalEnergy\s+\[.*?\]\s+([-+\d.eE]+)", sp.group(1))
            c = re.search(r"Converged\s+\[.*?\]\s+(true|false)", sp.group(1))
            energy = float(m.group(1)) if m else None
            converged = (c.group(1) == "true") if c else None
        frames.append({"index": index, "xyz_bohr": xyz, "energy": energy, "scf_converged": converged})
    return frames
