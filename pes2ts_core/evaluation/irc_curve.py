"""IRC reference curve as a mass-weighted arc-length parameterized polyline (V7.0 §3.1).

``IRCCurve`` wraps ``[N_frames, N, 3]`` frames of one *single-sided* IRC
(reactant -> TS or product -> TS, so ``s=0`` is the relaxed end and ``s=1`` the
TS).  The arc length of segment ``k`` is the mass-weighted Cartesian distance

    l_k = sqrt(sum_i m_i ||r_i(k+1) - r_i(k)||^2)

and ``s`` is the cumulative length normalized to ``[0, 1]`` (a linear
re-sampling of the same polyline therefore keeps ``s`` and every quantity
derived from it).  Interpolation and the finite-difference tangent are
piecewise linear / piecewise constant in ``s`` with an endpoint clamp.

``IRCCurveBundle`` binds a curve to its identity: ``reference_irc_id``, the
QM ``method``, the atom-order sha and the bundle (content) sha.  Only numpy is
imported (core never touches torch or the data zone).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from pes2ts_core.utils.hashing import sha256_bytes

__all__ = [
    "ATOMIC_MASS_AMU",
    "CURVE_SCHEMA_VERSION",
    "IRCCurve",
    "IRCCurveBundle",
    "IRCCurveError",
    "MASS_FALLBACK_AMU_PER_Z",
    "rigid_transform",
]

CURVE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_irc_curve_v1"
#: Isotropic masses (amu), Z = 1..36; unknown Z use ``MASS_FALLBACK_AMU_PER_Z * Z``.
ATOMIC_MASS_AMU: Final[dict[int, float]] = {
    1: 1.008, 2: 4.003, 3: 6.94, 4: 9.012, 5: 10.81, 6: 12.011, 7: 14.007, 8: 15.999,
    9: 18.998, 10: 20.180, 11: 22.990, 12: 24.305, 13: 26.982, 14: 28.085, 15: 30.974,
    16: 32.06, 17: 35.45, 18: 39.948, 19: 39.098, 20: 40.078, 21: 44.956, 22: 47.867,
    23: 50.942, 24: 51.996, 25: 54.938, 26: 55.845, 27: 58.933, 28: 58.693, 29: 63.546,
    30: 65.38, 31: 69.723, 32: 72.630, 33: 74.922, 34: 78.971, 35: 79.904, 36: 83.798,
}
MASS_FALLBACK_AMU_PER_Z: Final[float] = 2.0


class IRCCurveError(ValueError):
    """Typed rejection for malformed curves / bundles (stable ``.code``)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise IRCCurveError(code, detail)


def atomic_masses(atomic_numbers: tuple[int, ...]) -> np.ndarray:
    """Per-atom masses (amu) in atom order."""
    return np.asarray([ATOMIC_MASS_AMU.get(int(z), MASS_FALLBACK_AMU_PER_Z * int(z))
                       for z in atomic_numbers], dtype=np.float64)


def rigid_transform(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(R, t)`` of the weighted Kabsch fit ``R x_i + t ~= y_i``.

    Works for collinear / two-point inputs (the rotation about the axis is
    whatever the SVD returns; the residual is still minimal).  Coincident
    points give the identity transform.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    cx = (w[:, None] * x).sum(axis=0)
    cy = (w[:, None] * y).sum(axis=0)
    xc, yc = x - cx, y - cy
    cov = (w[:, None] * xc).T @ yc
    if not np.any(cov):
        return np.eye(3), cy - cx
    u, _s, vt = np.linalg.svd(cov)
    det = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, det]) @ u.T
    return rot, cy - rot @ cx


@dataclass(frozen=True, slots=True)
class IRCCurve:
    """Single-sided IRC polyline with normalized mass-weighted arc length ``s``."""

    frames: np.ndarray                 # (F, N, 3) float64 Å, s increasing
    atomic_numbers: tuple[int, ...]
    s: np.ndarray                      # (F,) in [0, 1], s[0] = 0, s[-1] = 1

    def __post_init__(self) -> None:
        frames = np.asarray(self.frames, dtype=np.float64)
        _require(frames.ndim == 3 and frames.shape[0] >= 2 and frames.shape[1] >= 2,
                 "CURVE_SHAPE", f"frames must be [F>=2,N>=2,3], got {frames.shape}")
        _require(bool(np.all(np.isfinite(frames))), "CURVE_NONFINITE", "frames")
        n = frames.shape[1]
        _require(len(self.atomic_numbers) == n and all(int(z) > 0 for z in self.atomic_numbers),
                 "ATOMS_INVALID", "atomic_numbers must have one positive Z per atom")
        s = np.asarray(self.s, dtype=np.float64)
        _require(s.shape == (frames.shape[0],), "CURVE_SHAPE", "s must be [F]")
        _require(bool(np.all(np.isfinite(s))) and s[0] == 0.0 and s[-1] == 1.0
                 and bool(np.all(np.diff(s) >= 0.0)), "CURVE_ARC_LENGTH",
                 "s must be finite, non-decreasing, start at 0 and end at 1")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "s", s)
        object.__setattr__(self, "atomic_numbers", tuple(int(z) for z in self.atomic_numbers))

    # -- construction --------------------------------------------------------
    @classmethod
    def from_frames(cls, frames: np.ndarray, atomic_numbers: tuple[int, ...]) -> "IRCCurve":
        """Build the curve from raw frames; ``s`` is the normalized arc length."""
        frames = np.asarray(frames, dtype=np.float64)
        _require(frames.ndim == 3 and frames.shape[0] >= 2 and frames.shape[1] >= 2,
                 "CURVE_SHAPE", f"frames must be [F>=2,N>=2,3], got {frames.shape}")
        _require(len(atomic_numbers) == frames.shape[1], "ATOMS_INVALID",
                 "one atomic number per atom required")
        masses = atomic_masses(atomic_numbers)
        deltas = np.diff(frames, axis=0)
        seg = np.sqrt((masses[None, :, None] * deltas ** 2).sum(axis=(1, 2)))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        s = cum / total if total > 0.0 else np.linspace(0.0, 1.0, len(cum))
        return cls(frames, atomic_numbers, s)

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def n_atoms(self) -> int:
        return int(self.frames.shape[1])

    @property
    def masses(self) -> np.ndarray:
        return atomic_masses(self.atomic_numbers)

    @property
    def arc_length(self) -> float:
        """Total mass-weighted arc length ``L*`` (Å·amu^1/2)."""
        deltas = np.diff(self.frames, axis=0)
        return float(np.sqrt((self.masses[None, :, None] * deltas ** 2).sum(axis=(1, 2))).sum())

    # -- geometry ------------------------------------------------------------
    @property
    def cartesian_arc_length(self) -> float:
        """Total unweighted Cartesian arc length (Å); the ``L*`` of the first-round reward."""
        deltas = np.diff(self.frames, axis=0)
        return float(np.sqrt((deltas ** 2).sum(axis=(1, 2))).sum())

    def interpolate(self, s: float) -> np.ndarray:
        """Frame at normalized arc length ``s`` (endpoint clamp, piecewise linear)."""
        s_c = float(np.clip(s, 0.0, 1.0))
        k = int(np.searchsorted(self.s, s_c, side="right") - 1)
        k = min(max(k, 0), self.n_frames - 2)
        span = self.s[k + 1] - self.s[k]
        frac = 0.0 if span <= 0.0 else (s_c - self.s[k]) / span
        return self.frames[k] + frac * (self.frames[k + 1] - self.frames[k])

    def tangent(self, s: float) -> np.ndarray:
        """dR/ds by centered finite differences (one-sided at the ends), Å per unit s."""
        h = 0.5 / (self.n_frames - 1)
        lo, hi = float(np.clip(s - h, 0.0, 1.0)), float(np.clip(s + h, 0.0, 1.0))
        width = hi - lo
        if width <= 0.0:
            return np.zeros_like(self.frames[0])
        return (self.interpolate(hi) - self.interpolate(lo)) / width

    def resample(self, n_points: int) -> "IRCCurve":
        """Re-sample the same polyline at ``n_points`` equidistant ``s`` values."""
        _require(n_points >= 2, "CURVE_SHAPE", "need at least two samples")
        return self.from_frames(np.stack([self.interpolate(u) for u in np.linspace(0.0, 1.0, n_points)]),
                                self.atomic_numbers)

    def reversed(self) -> "IRCCurve":
        """Same path with opposite direction (``s`` measured from the other end)."""
        return self.from_frames(self.frames[::-1].copy(), self.atomic_numbers)

    def project(self, xyz: np.ndarray, mask: np.ndarray, *, s_lo: float = 0.0, s_hi: float = 1.0,
                n_grid: int = 21, n_refine: int = 12) -> tuple[float, float]:
        """Nearest anchor in ``[s_lo, s_hi]``: coarse grid + golden-section refine.

        Distance = Kabsch RMSD of the ``mask`` atoms after optimal rigid
        alignment of the curve frame onto ``xyz``.  Returns ``(s, rmsd)``.
        """
        xyz = np.asarray(xyz, dtype=np.float64)
        w = np.asarray(mask, dtype=np.float64)

        def rms(s: float) -> float:
            anchor = self.interpolate(s)
            rot, t = rigid_transform(anchor, xyz, w)
            fitted = (rot @ anchor.T).T + t
            return float(np.sqrt((w * ((fitted - xyz) ** 2).sum(axis=1)).sum() / w.sum()))

        lo, hi = max(0.0, s_lo), min(1.0, s_hi)
        grid = np.linspace(lo, hi, max(n_grid, 3))
        values = [rms(u) for u in grid]
        k = int(np.argmin(values))
        a = grid[max(k - 1, 0)]
        b = grid[min(k + 1, len(grid) - 1)]
        golden = 0.5 * (np.sqrt(5.0) - 1.0)
        c = b - golden * (b - a)
        d = a + golden * (b - a)
        fc, fd = rms(c), rms(d)
        for _ in range(max(n_refine, 0)):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - golden * (b - a)
                fc = rms(c)
            else:
                a, c, fc = c, d, fd
                d = a + golden * (b - a)
                fd = rms(d)
        s_best = float(0.5 * (a + b))
        candidates = [(values[k], float(grid[k])), (fc, float(c)), (fd, float(d)),
                      (rms(s_best), s_best)]
        best_rmsd, best_s = min(candidates, key=lambda item: item[0])
        return best_s, best_rmsd

    # -- I/O -----------------------------------------------------------------
    @property
    def content_sha256(self) -> str:
        """Sha over the float64 frame bytes, the atom order and ``s``."""
        return curve_content_sha256(self.frames, self.atomic_numbers, self.s)

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"frames": self.frames, "atomic_numbers": np.asarray(self.atomic_numbers, dtype=np.int64),
                "s": self.s}

    def save(self, path: str | Path) -> None:
        np.savez(path, schema_version=np.asarray(CURVE_SCHEMA_VERSION), **self.to_arrays())

    @classmethod
    def load(cls, path: str | Path) -> "IRCCurve":
        with np.load(path, allow_pickle=False) as data:
            schema = str(data["schema_version"])
            _require(schema == CURVE_SCHEMA_VERSION, "CURVE_SCHEMA", f"{schema} != {CURVE_SCHEMA_VERSION}")
            frames = np.asarray(data["frames"], dtype=np.float64)
            return cls(frames, tuple(int(z) for z in data["atomic_numbers"]),
                       np.asarray(data["s"], dtype=np.float64))


def atom_order_sha256(atomic_numbers: tuple[int, ...]) -> str:
    """Identity sha of the atom order (element sequence, 0-based positions)."""
    return sha256_bytes(",".join(f"{i}:{int(z)}" for i, z in enumerate(atomic_numbers)).encode())


def curve_content_sha256(frames: np.ndarray, atomic_numbers: tuple[int, ...], s: np.ndarray) -> str:
    """Content sha over the float64 frame bytes, the atom order and ``s``."""
    hasher = sha256_bytes(atom_order_sha256(atomic_numbers).encode()
                          + np.ascontiguousarray(frames, dtype=np.float64).tobytes()
                          + np.ascontiguousarray(s, dtype=np.float64).tobytes())
    return hasher


@dataclass(frozen=True, slots=True)
class IRCCurveBundle:
    """Curve + identity: reference id, QM method, atom-order sha and bundle sha."""

    curve: IRCCurve
    reference_irc_id: str
    method: str
    bundle_sha256: str
    reference_access_log_ref: str | None = None   # truth access-log ref (ingest only)

    def __post_init__(self) -> None:
        _require(bool(self.reference_irc_id) and bool(self.method), "IDENTITY_MISSING",
                 "reference_irc_id and method are required")
        _require(len(self.bundle_sha256) == 64, "BUNDLE_SHA_INVALID", "bundle_sha256 must be sha256 hex")

    @classmethod
    def of(cls, curve: IRCCurve, reference_irc_id: str, method: str,
           bundle_sha256: str | None = None,
           reference_access_log_ref: str | None = None) -> "IRCCurveBundle":
        """Bind a curve; the bundle sha defaults to the content sha."""
        return cls(curve, reference_irc_id, method, bundle_sha256 or curve.content_sha256,
                   reference_access_log_ref)

    @property
    def atom_order_sha256(self) -> str:
        return atom_order_sha256(self.curve.atomic_numbers)

    @property
    def arc_length(self) -> float:
        return self.curve.arc_length
