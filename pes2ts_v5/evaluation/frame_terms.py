"""Per-frame terms for the V6.1 dual-decoder tracks (frozen metric math).

Ported from the frozen V5.4.3 evaluator (``frame_terms`` / per-curve rows /
paired cluster bootstrap only).  MOVE reports the frozen family: CRG-macro RMSE,
RMSE/Zero, ``direction@3``, event-sign accuracy, atom dead-zone rate (DZR), cap
hit rate and effective-atom cosine; PROCESS reports ``q`` MAE/RMSE, ranking
accuracy, endpoint Brier/AUPRC/AUROC.  ``pair dead`` (historical evaluator)
and atom-level DZR are kept as SEPARATE numbers (design §2).

The paired bootstrap uses 10,000 draws with seed root ``20261102`` and the
frozen pairing rule: curve (reaction cluster) is the resampling unit, seeds are
averaged per draw, missing curves are dropped on both sides (never imputed).

No checkpoint selection and no data reading happen here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np

SIGN_PAIR_THRESHOLD: Final[float] = 0.005
EFFECTIVE_ATOM_THRESHOLD: Final[float] = 0.02
ATOM_DEAD_THRESHOLD: Final[float] = 0.005
COSINE_SOFT_NORM: Final[float] = 1e-4
CAP_HIT_THRESHOLD: Final[float] = 0.20
DZR_TEACHER_THRESHOLD: Final[float] = 0.04
DZR_PRED_THRESHOLD: Final[float] = 0.02
FIXED_COVERAGE_TOPK: Final[int] = 3
BOOTSTRAP_DRAWS: Final[int] = 10_000
BOOTSTRAP_SEED_ROOT: Final[int] = 20261102
CI_LOW_PERCENTILE: Final[float] = 2.5
CI_HIGH_PERCENTILE: Final[float] = 97.5
DENOM_EPS: Final[float] = 1e-6
REPORT_SCHEMA: Final[str] = "pes2ts_v6_dual_decoder_eval_v1"


class EvalError(RuntimeError):
    """Typed evaluation refusal."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)


@dataclass(frozen=True)
class EvalFrame:
    """One evaluated frame: model outputs + unfiltered labels/metric geometry."""

    curve_id: str
    u: np.ndarray                      # [K,3] predicted displacement (dataset order)
    y: np.ndarray                      # [K,3] teacher displacement
    pair_slots: np.ndarray             # [P,2] key-slot pairs (i<j)
    pair_offsets: np.ndarray           # [P,3] current key-pair vectors
    direction: str = "forward"
    stratum: str = ""
    intent_class: str = ""
    move_eligible: bool = True
    u0: np.ndarray | None = None
    key_v: np.ndarray | None = None
    q_pred: float | None = None
    q_true: float | None = None
    endpoint_logit: float | None = None
    endpoint_label: int | None = None


@dataclass
class FrameTerms:
    """All per-frame quantities the aggregations need (never re-derived)."""

    curve_id: str
    n_key_rows: int
    n_pairs: int
    mse: float
    mse_zero: float
    sign_accuracy: float | None
    n_active_pairs: int
    n_dead_pairs: int
    fixed_direction: float | None
    topk_overlap: float | None
    dd_abs_error_sum: float
    dd_count: int
    cos_values: np.ndarray
    n_dead_atoms: int
    n_cap_hits: int
    basis_residuals: np.ndarray
    stratum: str
    intent_class: str
    direction: str
    move_eligible: bool = True
    q_abs_error: float | None = None
    q_sq_error: float | None = None
    endpoint_score: float | None = None
    endpoint_label: int | None = None


def exact_delta_d(u: np.ndarray, slots: np.ndarray,
                  offsets: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    slots = np.asarray(slots, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.float64)
    if int(slots.shape[0]) == 0:
        return np.zeros(0)
    displacement = u[slots[:, 1]] - u[slots[:, 0]]
    return (np.linalg.norm(offsets + displacement, axis=-1)
            - np.linalg.norm(offsets, axis=-1))


def topk_pair_indices(values: np.ndarray, k: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if int(k) <= 0 or array.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((np.arange(array.size), -np.abs(array)))
    return order[:min(int(k), int(array.size))].astype(np.int64)


def fixed_coverage_at_k(dd_y: np.ndarray, dd_u: np.ndarray, *,
                        k: int = FIXED_COVERAGE_TOPK
                        ) -> dict[str, Any]:
    dd_y = np.asarray(dd_y, dtype=np.float64).reshape(-1)
    dd_u = np.asarray(dd_u, dtype=np.float64).reshape(-1)
    if dd_y.size != dd_u.size:
        raise EvalError("V661_EVAL_PAIR_SHAPE",
                        f"dd sizes differ ({dd_y.size} vs {dd_u.size})")
    if dd_y.size == 0:
        return {"direction": None, "topk_overlap": None, "k": 0}
    kk = min(int(k), int(dd_y.size))
    teacher = topk_pair_indices(dd_y, kk)
    prediction = topk_pair_indices(dd_u, kk)
    hits = (np.sign(dd_u[teacher]) == np.sign(dd_y[teacher])) & (
        np.abs(dd_u[teacher]) >= SIGN_PAIR_THRESHOLD)
    overlap = len(set(teacher.tolist()) & set(prediction.tolist()))
    return {"direction": float(hits.mean()),
            "topk_overlap": float(overlap) / float(kk), "k": int(kk)}


def soft_cosine(u: np.ndarray, y: np.ndarray,
                soft: float = COSINE_SOFT_NORM) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    numerator = np.sum(u * y, axis=-1)
    denominator = np.sqrt(np.sum(u * u, axis=-1) + soft * soft) * np.sqrt(
        np.sum(y * y, axis=-1) + soft * soft)
    return numerator / np.maximum(denominator, 1e-12)


def _basis_projection_residual(key_v: np.ndarray,
                               residual: np.ndarray) -> np.ndarray:
    basis = np.asarray(key_v, dtype=np.float64).transpose(0, 2, 1)
    pinv = np.linalg.pinv(basis)
    coefficients = np.einsum("kcd,kd->kc", pinv, residual)
    projection = np.einsum("kdc,kc->kd", basis, coefficients)
    norms = np.linalg.norm(residual, axis=-1)
    keep = norms > 1e-9
    if not bool(keep.any()):
        return np.zeros(0)
    return (np.linalg.norm((residual - projection)[keep], axis=-1)
            / norms[keep])


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-max(min(float(x), 60.0), -60.0))))


def frame_terms(frame: EvalFrame, *, topk: int = FIXED_COVERAGE_TOPK
                ) -> FrameTerms:
    """All per-frame quantities (frozen §9.1/§9.2 definitions, no re-derive)."""
    u = np.asarray(frame.u, dtype=np.float64)
    y = np.asarray(frame.y, dtype=np.float64)
    slots = np.asarray(frame.pair_slots, dtype=np.int64)
    offsets = np.asarray(frame.pair_offsets, dtype=np.float64)
    q_abs = (None if frame.q_pred is None or frame.q_true is None
             else abs(float(frame.q_pred) - float(frame.q_true)))
    q_sq = None if q_abs is None else q_abs * q_abs
    endpoint_score = (None if frame.endpoint_logit is None
                      else _sigmoid(float(frame.endpoint_logit)))
    if not frame.move_eligible:
        return FrameTerms(
            curve_id=str(frame.curve_id), n_key_rows=int(u.shape[0]),
            n_pairs=int(slots.shape[0]), mse=float("nan"),
            mse_zero=float("nan"), sign_accuracy=None, n_active_pairs=0,
            n_dead_pairs=0, fixed_direction=None, topk_overlap=None,
            dd_abs_error_sum=0.0, dd_count=0, cos_values=np.zeros(0),
            n_dead_atoms=0, n_cap_hits=0, basis_residuals=np.zeros(0),
            stratum=str(frame.stratum), intent_class=str(frame.intent_class),
            direction=str(frame.direction), move_eligible=False,
            q_abs_error=q_abs, q_sq_error=q_sq,
            endpoint_score=endpoint_score,
            endpoint_label=frame.endpoint_label)
    residual = u - y
    mse = float(np.mean(np.sum(residual * residual, axis=-1)))
    mse_zero = float(np.mean(np.sum(y * y, axis=-1)))
    y_norms = np.linalg.norm(y, axis=-1)
    dd_y = exact_delta_d(y, slots, offsets)
    dd_u = exact_delta_d(u, slots, offsets)
    sign_accuracy = None
    n_active = n_dead = 0
    if dd_y.size:
        significant = np.abs(dd_y) >= SIGN_PAIR_THRESHOLD
        n_active = int(significant.sum())
        if n_active:
            correct = (np.sign(dd_u[significant]) == np.sign(dd_y[significant])) & (
                np.abs(dd_u[significant]) >= SIGN_PAIR_THRESHOLD)
            n_dead = int((np.abs(dd_u[significant]) < SIGN_PAIR_THRESHOLD).sum())
            sign_accuracy = float(correct.mean())
    coverage = fixed_coverage_at_k(dd_y, dd_u, k=int(topk))
    effective = y_norms > EFFECTIVE_ATOM_THRESHOLD
    cos_values = (soft_cosine(u[effective], y[effective])
                  if bool(effective.any()) else np.zeros(0))
    u_norms = np.linalg.norm(u, axis=-1)
    n_dead_atoms = int((u_norms < ATOM_DEAD_THRESHOLD).sum())
    n_cap_hits = int((u_norms >= CAP_HIT_THRESHOLD).sum())
    basis = np.zeros(0)
    if frame.u0 is not None and frame.key_v is not None:
        basis = _basis_projection_residual(
            np.asarray(frame.key_v, dtype=np.float64),
            y - np.asarray(frame.u0, dtype=np.float64))
    return FrameTerms(
        curve_id=str(frame.curve_id), n_key_rows=int(u.shape[0]),
        n_pairs=int(dd_y.size), mse=mse, mse_zero=mse_zero,
        sign_accuracy=sign_accuracy, n_active_pairs=n_active,
        n_dead_pairs=n_dead, fixed_direction=coverage["direction"],
        topk_overlap=coverage["topk_overlap"],
        dd_abs_error_sum=(float(np.abs(dd_u - dd_y).sum())
                          if dd_y.size else 0.0),
        dd_count=int(dd_y.size),
        cos_values=np.asarray(cos_values, dtype=np.float64),
        n_dead_atoms=n_dead_atoms, n_cap_hits=n_cap_hits,
        basis_residuals=np.asarray(basis, dtype=np.float64),
        stratum=str(frame.stratum), intent_class=str(frame.intent_class),
        direction=str(frame.direction), move_eligible=True,
        q_abs_error=q_abs, q_sq_error=q_sq, endpoint_score=endpoint_score,
        endpoint_label=frame.endpoint_label)
