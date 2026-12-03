
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, Mapping

import torch
import torch.nn.functional as F

from pes2ts_v5.losses.move_loss import (
    COS_ACTIVE_THRESHOLD,
    D0_NORMALIZATION,
    HUBER_DELTA,
    LAMBDA_COS,
    LAMBDA_PAIR,
    _require,
    global_pair_rows_to_slots,
    move_frame_mask,
    move_track_loss,
    pair_unit_vectors,
    radial_huber,
    soft_cosine,
)

LAMBDA_RANK: Final[float] = 0.5
LAMBDA_Q: Final[float] = 0.5
LAMBDA_ENDPOINT: Final[float] = 0.012385049119773344
RANK_MARGIN: Final[float] = 0.1
Q_HUBER_DELTA: Final[float] = 0.1
LOSS_COEFFICIENTS: Final[dict[str, float]] = {
    "lambda_pair": LAMBDA_PAIR, "lambda_cos": LAMBDA_COS,
    "lambda_rank": LAMBDA_RANK, "lambda_q": LAMBDA_Q,
    "lambda_endpoint": LAMBDA_ENDPOINT}
MOVE_FRAME_MASK_RULE: Final[str] = "label_status_ok_only"
PROCESS_FRAME_MASK_RULE: Final[str] = "endpoint_label_mask_all_statuses"

def build_order_pairs(supervision: Mapping[str, Any],
                      curve_ids: Sequence[str], *, min_gap: float = 0.05,
                      max_pairs: int = 256,
                      pairs_source: str = "curve_id",
                      group_keys: Sequence[str] | None = None
                      ) -> torch.Tensor:
    q = supervision.get("q_true")
    mask = supervision.get("q_mask")
    if q is None or mask is None:
        return torch.zeros(2, 0, dtype=torch.long)
    q = q.detach().cpu().reshape(-1).tolist()
    valid = mask.detach().cpu().reshape(-1).tolist()
    keys = (list(group_keys) if pairs_source == "group_key"
            and group_keys is not None else list(curve_ids))
    groups: dict[str, list[int]] = {}
    for row, curve in enumerate(keys):
        if row < len(valid) and valid[row]:
            groups.setdefault(str(curve), []).append(row)
    pairs: list[tuple[int, int]] = []
    for rows in groups.values():
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                i, j = rows[a], rows[b]
                if abs(float(q[j]) - float(q[i])) < float(min_gap):
                    continue
                pairs.append((i, j) if q[i] < q[j] else (j, i))
                if len(pairs) >= int(max_pairs):
                    break
            if len(pairs) >= int(max_pairs):
                break
    if not pairs:
        return torch.zeros(2, 0, dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()

def ranking_loss(q_pred: torch.Tensor, order_pairs: torch.Tensor, *,
                 margin: float = RANK_MARGIN,
                 frame_weight: torch.Tensor | None = None) -> dict[str, Any]:
    _require(float(margin) > 0.0, "V661_LOSS_RANK_MARGIN", "margin must be > 0")
    q = q_pred.reshape(-1).to(dtype=torch.float32)
    pairs = order_pairs.to(device=q.device).long()
    zero = torch.zeros((), dtype=q.dtype, device=q.device)
    if int(pairs.numel()) == 0:
        return {"l_rank": zero, "n_rank_pairs": 0}
    pi, pj = pairs[0], pairs[1]
    n_rows = int(q.numel())
    _require(bool((pi >= 0).all() and (pi < n_rows).all()
                  and (pj >= 0).all() and (pj < n_rows).all()),
             "V661_LOSS_RANK_BOUNDS", "order_pairs outside the graph rows")
    m = float(margin)
    term = F.softplus((m - (q[pj] - q[pi])) / m)
    if frame_weight is None:
        loss = term.mean()
    else:
        w = frame_weight.reshape(-1).to(device=q.device, dtype=q.dtype)
        pair_w = 0.5 * (w[pi] + w[pj])
        denominator = pair_w.sum()
        loss = (zero if float(denominator) == 0.0
                else (pair_w * term).sum() / denominator)
    return {"l_rank": loss, "n_rank_pairs": int(pi.numel())}

def progress_loss(q_pred: torch.Tensor, q_true: torch.Tensor,
                  q_mask: torch.Tensor, *,
                  frame_weight: torch.Tensor | None = None,
                  huber_delta: float = Q_HUBER_DELTA) -> dict[str, Any]:
    qp = q_pred.reshape(-1).to(dtype=torch.float32)
    qt = q_true.reshape(-1).to(device=qp.device, dtype=torch.float32)
    keep = q_mask.reshape(-1).to(device=qp.device, dtype=torch.bool)
    _require(int(qp.numel()) == int(qt.numel()) == int(keep.numel()),
             "V661_LOSS_Q_SHAPE", "q tensors disagree on row count")
    _require(bool(torch.isfinite(qp[keep]).all())
             and bool(torch.isfinite(qt[keep]).all()),
             "V661_LOSS_Q_NONFINITE", "non-finite q on a valid row")
    if frame_weight is None:
        w_row = keep.to(qp.dtype)
    else:
        w = frame_weight.reshape(-1).to(device=qp.device, dtype=qp.dtype)
        w_row = keep.to(qp.dtype) * w
    error = torch.abs(qp - qt)
    delta = float(huber_delta)
    term = torch.where(error <= delta, 0.5 * error * error,
                       delta * (error - 0.5 * delta))
    denominator = w_row.sum()
    n_valid = int(keep.sum())
    loss = torch.zeros((), dtype=qp.dtype, device=qp.device)
    if float(denominator) > 0.0 and n_valid:
        loss = (w_row * term).sum() / denominator
    return {"l_q": loss, "n_q_rows": n_valid}

def endpoint_loss(logit: torch.Tensor, y_endpoint: torch.Tensor,
                  endpoint_mask: torch.Tensor, *,
                  endpoint_pos_weight: float = 1.0,
                  label_smoothing: float = 0.0,
                  frame_weight: torch.Tensor | None = None
                  ) -> dict[str, Any]:
    _require(float(endpoint_pos_weight) >= 0.0, "V661_LOSS_POS_WEIGHT",
             "endpoint_pos_weight must be >= 0")
    y = y_endpoint.reshape(-1).to(dtype=torch.float32)
    logit = logit.reshape(-1).to(device=y.device, dtype=torch.float32)
    keep = endpoint_mask.reshape(-1).to(device=y.device, dtype=torch.bool)
    _require(int(y.numel()) == int(logit.numel()) == int(keep.numel()),
             "V661_LOSS_ENDPOINT_SHAPE", "endpoint tensors disagree")
    target = y[keep]
    _require(bool(((target == 0.0) | (target == 1.0)).all()),
             "V661_LOSS_ENDPOINT_TARGET", "y_endpoint must be binary")
    smoothing = float(label_smoothing)
    if smoothing:
        y = y * (1.0 - smoothing) + smoothing / 2.0
    class_row = torch.where(
        y > 0.5, torch.full_like(y, float(endpoint_pos_weight)),
        torch.ones_like(y))
    keep_f = keep.to(dtype=logit.dtype)
    if frame_weight is None:
        w_row = keep_f * class_row
    else:
        w = frame_weight.reshape(-1).to(device=y.device, dtype=logit.dtype)
        w_row = keep_f * w * class_row
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    denominator = w_row.sum()
    n_rows = int(keep.sum())
    loss = torch.zeros((), dtype=logit.dtype, device=logit.device)
    if float(denominator) > 0.0 and n_rows:
        loss = (w_row * bce).sum() / denominator
    return {"l_endpoint": loss, "n_endpoint_rows": n_rows,
            "pos_weight": float(endpoint_pos_weight),
        "label_smoothing": float(label_smoothing)}

def process_track_loss(
        out: Mapping[str, torch.Tensor], *,
        q_true: torch.Tensor, q_mask: torch.Tensor,
        order_pairs: torch.Tensor, y_endpoint: torch.Tensor,
        endpoint_mask: torch.Tensor, endpoint_pos_weight: float,
        frame_weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0, lambda_rank: float = LAMBDA_RANK,
        rank_margin: float = RANK_MARGIN) -> dict[str, Any]:
    rank = ranking_loss(out["order_score"], order_pairs,
                        margin=float(rank_margin),
                        frame_weight=frame_weight)
    q_out = progress_loss(out["q"], q_true, q_mask, frame_weight=frame_weight)
    ep = endpoint_loss(out["endpoint_logit"], y_endpoint, endpoint_mask,
                       endpoint_pos_weight=float(endpoint_pos_weight),
                       label_smoothing=float(label_smoothing),
                       frame_weight=frame_weight)
    total = (float(lambda_rank) * rank["l_rank"] + LAMBDA_Q * q_out["l_q"]
             + LAMBDA_ENDPOINT * ep["l_endpoint"])
    _require(bool(torch.isfinite(total)), "V661_LOSS_NONFINITE", "PROCESS loss")
    return {
        "loss": total, "l_rank": rank["l_rank"], "l_q": q_out["l_q"],
        "l_endpoint": ep["l_endpoint"],
        "n_rank_pairs": rank["n_rank_pairs"], "n_q_rows": q_out["n_q_rows"],
        "n_endpoint_rows": ep["n_endpoint_rows"],
        "endpoint_pos_weight": float(endpoint_pos_weight),
        "lambda_rank": float(lambda_rank), "lambda_q": LAMBDA_Q,
        "rank_margin": float(rank_margin),
        "label_smoothing": float(label_smoothing),
        "lambda_endpoint": LAMBDA_ENDPOINT, "track": "process"}

def track_has_supervision(*, move_mask: torch.Tensor,
                          process_mask: torch.Tensor) -> dict[str, bool]:
    return {"move": bool(move_mask.any()), "process": bool(process_mask.any())}

def estimate_endpoint_pos_weight(y_endpoint: torch.Tensor,
                                 endpoint_mask: torch.Tensor) -> float:
    y = y_endpoint.reshape(-1).to(dtype=torch.bool)
    mask = endpoint_mask.reshape(-1).to(dtype=torch.bool)
    picked = y[mask]
    n_pos = int((picked == 1).sum())
    n_neg = int((picked == 0).sum())
    return float(n_neg / n_pos) if n_pos > 0 else 1.0

__all__ = [
    "COS_ACTIVE_THRESHOLD", "D0_NORMALIZATION", "HUBER_DELTA",
    "LAMBDA_COS", "LAMBDA_ENDPOINT", "LAMBDA_PAIR", "LAMBDA_Q", "LAMBDA_RANK",
    "LOSS_COEFFICIENTS", "MOVE_FRAME_MASK_RULE", "PROCESS_FRAME_MASK_RULE",
    "Q_HUBER_DELTA", "RANK_MARGIN", "build_order_pairs",
    "endpoint_loss", "estimate_endpoint_pos_weight", "global_pair_rows_to_slots",
    "move_frame_mask", "move_track_loss", "pair_unit_vectors",
    "process_track_loss", "progress_loss", "radial_huber", "ranking_loss",
    "soft_cosine", "track_has_supervision",
]
