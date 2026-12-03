"""Flow-teacher vector field (V7.0 §3.2): tangential advance + lateral correction.

For a structure ``R_t`` anchored at normalized arc length ``s_t`` of the IRC

    v_t^* = v_t^parallel + kappa * v_t^perp
    v_t^parallel = A_t [R*(min(1, s_t + h_s)) - R*(s_t)]
    v_t^perp     = Align(R*(s_proj), R_t) - R_t

where ``A_t`` is the rigid transform that maps the anchor frame onto ``R_t``
(weighted Kabsch on the active atoms), ``s_proj`` the minimum-distance
projection of ``R_t`` on the curve (searched locally around ``s_t``) and
``h_s = 0.02`` the look-ahead.  ``v_t^perp`` is the post-fit residual, i.e.
the *shape* deviation of the active core from the anchor: a rigid offset of
the whole core is invisible by construction (that is what makes the field
equivariant), while any internal distortion is pulled back onto the curve.
The field is bound to the active atoms (``target_displacement`` is exactly
zero outside the mask) and ``target_active_action`` is its per-component
capped version (``|a| <= 0.20 Å``).  Translation invariant and SO(3)
equivariant:

    teacher_field(curve, s, Q R + d) = Q teacher_field(curve, s, R).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from pes2ts_core.evaluation.irc_curve import IRCCurve, rigid_transform

__all__ = [
    "DEFAULT_H_S",
    "DEFAULT_KAPPA",
    "VECTOR_FIELD_VERSION",
    "TeacherField",
    "VectorFieldError",
    "teacher_field",
]

VECTOR_FIELD_VERSION: Final[str] = "rp_vector_field_v1"
DEFAULT_KAPPA: Final[float] = 0.5
#: Look-ahead ``h_s`` (plan §3.2 engineering initial value).
DEFAULT_H_S: Final[float] = 0.02
#: Per-component action cap (Å), MoveProcessContract / RP action box.
ACTION_CAP_A: Final[float] = 0.20


class VectorFieldError(ValueError):
    """Typed rejection for malformed field inputs."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class TeacherField:
    """Teacher vector at one step (all arrays ``[N, 3]``, zero outside the mask)."""

    target_displacement: np.ndarray   # v* (uncapped)
    target_active_action: np.ndarray  # Bound(v*) with |component| <= cap
    v_parallel: np.ndarray            # tangential advance
    v_perp: np.ndarray                # lateral correction toward the curve
    s_anchor: float                   # causal anchor used for the tangent
    s_projected: float                # minimum-distance projection of R_t
    kappa: float
    #: SO(3) rotation mapping the anchor frame onto ``xyz_t`` (gradients and
    #: vectors of this step share it).
    rotation: np.ndarray
    version: str = VECTOR_FIELD_VERSION


def teacher_field(curve: IRCCurve, s_anchor: float, xyz_t: np.ndarray, active_mask: np.ndarray, *,
                  kappa: float = DEFAULT_KAPPA, hs: float = DEFAULT_H_S, cap: float = ACTION_CAP_A,
                  projection_window: float = 0.05, n_grid: int = 9, n_refine: int = 12) -> TeacherField:
    """Teacher vector ``v*`` for structure ``xyz_t`` anchored at ``s_anchor``.

    ``projection_window`` bounds the minimum-distance search around the
    anchor (the causal forward window); ``n_grid``/``n_refine`` control that
    local projection.  A zero tangent gives ``v_parallel = 0``; a zero
    look-ahead or ``cap`` is refused.
    """
    xyz = np.asarray(xyz_t, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=bool)
    if xyz.shape != (curve.n_atoms, 3) or mask.shape != (curve.n_atoms,):
        raise VectorFieldError("SHAPE", f"xyz {xyz.shape} / mask {mask.shape} vs curve N={curve.n_atoms}")
    if not bool(np.all(np.isfinite(xyz))) or not bool(mask.any()):
        raise VectorFieldError("INPUT_INVALID", "xyz must be finite and the mask non-empty")
    if not (np.isfinite(kappa) and kappa >= 0.0 and hs > 0.0 and cap > 0.0):
        raise VectorFieldError("CONFIG_INVALID", "need kappa >= 0, hs > 0 and cap > 0")
    s_anchor = float(np.clip(s_anchor, 0.0, 1.0))

    s_proj, _rmsd = curve.project(xyz, mask, s_lo=s_anchor - projection_window,
                                  s_hi=s_anchor + projection_window, n_grid=n_grid, n_refine=n_refine)
    anchor = curve.interpolate(s_proj)
    rot, shift = rigid_transform(anchor, xyz, mask.astype(np.float64))
    fitted = (rot @ anchor.T).T + shift
    v_perp = fitted - xyz

    # Tangential advance along the IRC tangent at the anchor (look-ahead clamped to 1).
    advance = curve.interpolate(min(1.0, s_anchor + hs)) - curve.interpolate(s_anchor)
    tangent = curve.tangent(s_anchor)
    v_parallel = (rot @ advance.T).T
    if not np.any(tangent):
        v_parallel = np.zeros_like(v_parallel)  # zero-tangent guard (degenerate curve)

    v_star = (v_parallel + kappa * v_perp) * mask[:, None]
    capped = np.clip(v_star, -cap, cap) * mask[:, None]
    return TeacherField(v_star, capped, v_parallel * mask[:, None], v_perp * mask[:, None],
                        s_anchor, float(s_proj), float(kappa), rot)
