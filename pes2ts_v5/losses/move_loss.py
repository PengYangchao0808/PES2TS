
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, Mapping

import torch

from pes2ts_v5.models.dual_decoder.contracts import DualDecoderError

LAMBDA_PAIR: Final[float] = 0.5
LAMBDA_COS: Final[float] = 0.02
D0_NORMALIZATION: Final[float] = 0.08
HUBER_DELTA: Final[float] = 0.25
COS_ACTIVE_THRESHOLD: Final[float] = 0.02
COS_SOFT_NORM: Final[float] = 1e-4

def _require(cond: bool, code: str, detail: str) -> None:
    if not cond:
        raise DualDecoderError(code, detail)

def global_pair_rows_to_slots(pair_index: torch.Tensor, key_index: torch.Tensor,
                              n_nodes: int) -> torch.Tensor:
    node_to_slot = torch.full((int(n_nodes),), -1, dtype=torch.long,
                              device=key_index.device)
    node_to_slot[key_index] = torch.arange(int(key_index.numel()),
                                           device=key_index.device)
    slots = node_to_slot[pair_index.long()]
    if int(slots.numel()) and bool((slots < 0).any()):
        raise DualDecoderError(
            "V661_LOSS_PAIR_NOT_KEY", "pair_index rows are not key atoms")
    return slots

def radial_huber(error: torch.Tensor, delta: float = HUBER_DELTA
                 ) -> torch.Tensor:
    quad = 0.5 * error * error
    linear = float(delta) * (error - 0.5 * float(delta))
    return torch.where(error <= float(delta), quad, linear)

def soft_cosine(u: torch.Tensor, y: torch.Tensor,
                soft: float = COS_SOFT_NORM) -> torch.Tensor:
    numerator = (u * y).sum(dim=-1)
    denominator = torch.sqrt(u.pow(2).sum(dim=-1) + float(soft) ** 2) \
        * torch.sqrt(y.pow(2).sum(dim=-1) + float(soft) ** 2)
    return numerator / denominator.clamp(min=1e-12)

def move_dead_zone_penalty(y: torch.Tensor, u: torch.Tensor, *,
                           active_threshold: float = COS_ACTIVE_THRESHOLD,
                           dead_threshold: float = COS_ACTIVE_THRESHOLD
                           ) -> torch.Tensor:
    y_norm = y.norm(dim=-1)
    u_norm = u.norm(dim=-1)
    active = y_norm >= float(active_threshold)
    dead = active & (u_norm < float(dead_threshold))
    if not bool(dead.any()):
        return torch.zeros((), dtype=y.dtype, device=y.device)
    hinge = (1.0 - u_norm / float(dead_threshold)).clamp(min=0.0) ** 2
    penalty = (hinge * dead.to(y.dtype)).sum()
    return penalty / active.to(y.dtype).sum().clamp(min=1.0)

def pair_unit_vectors(pos: torch.Tensor, key_index: torch.Tensor,
                      pair_index: torch.Tensor) -> torch.Tensor:
    if int(pair_index.numel()) == 0:
        return torch.zeros(0, 3, dtype=pos.dtype, device=pos.device)
    pi, pj = pair_index[0].long(), pair_index[1].long()
    delta = pos[key_index][pj] - pos[key_index][pi]
    dist = delta.norm(dim=-1)
    safe = dist > 1e-12
    return torch.where(safe.unsqueeze(-1),
                       delta / dist.clamp(min=1e-12).unsqueeze(-1),
                       torch.zeros_like(delta))

def move_frame_mask(label_status: Sequence[str], device=None) -> torch.Tensor:
    return torch.tensor([str(s) == "ok" for s in label_status],
                        dtype=torch.bool, device=device)

def move_track_loss(
        out: Mapping[str, torch.Tensor], *,
        y_teacher: torch.Tensor, degK: torch.Tensor, key_ptr: torch.Tensor,
        pos: torch.Tensor, key_index: torch.Tensor,
        pair_index: torch.Tensor | None,
        frame_mask: torch.Tensor, frame_weight: torch.Tensor | None = None,
        lambda_cos: float = LAMBDA_COS,
        move_dead_zone_weight: float = 0.0) -> dict[str, Any]:
    u = out["u"]
    y = y_teacher.to(device=u.device, dtype=u.dtype)
    _require(bool(torch.isfinite(u).all()) and bool(torch.isfinite(y).all()),
             "V661_LOSS_NONFINITE", "u/y contain non-finite values")
    pi = pair_index
    if pi is not None and int(pi.numel()):
        pi = global_pair_rows_to_slots(
            pi.to(device=u.device), key_index.to(device=u.device),
            int(pos.shape[0]))
    n_graphs = int(key_ptr.shape[0]) - 1
    lo, hi = key_ptr[:-1], key_ptr[1:]
    active = hi > lo
    mask = frame_mask.to(device=u.device, dtype=torch.bool)
    _require(tuple(mask.shape) == (n_graphs,), "V661_LOSS_MASK_SHAPE",
             f"MOVE frame_mask must be [{n_graphs}]")
    active = active & mask
    _require(int(active.sum()) > 0, "V661_LOSS_NO_ELIGIBLE_FRAMES",
             "batch has no MOVE-eligible frames")
    if frame_weight is None:
        weight = torch.ones(n_graphs, dtype=u.dtype, device=u.device)
    else:
        weight = frame_weight.to(device=u.device, dtype=u.dtype)
    keep = active.to(u.dtype)
    w_batch = keep * weight
    atom_frame = torch.repeat_interleave(
        torch.arange(n_graphs, device=u.device), (hi - lo).clamp(min=0))
    w_raw = 1.0 / degK.to(device=u.device, dtype=u.dtype).clamp(min=1.0)
    w_sum = torch.zeros(n_graphs, dtype=u.dtype, device=u.device).index_add(
        0, atom_frame, w_raw)
    atom_w = w_raw / w_sum[atom_frame].clamp(min=1e-12)
    error = (u - y).norm(dim=-1) / D0_NORMALIZATION
    l_atom = torch.zeros(n_graphs, dtype=u.dtype,
                         device=u.device).index_add(
        0, atom_frame, atom_w * radial_huber(error))
    dead_penalty = (float(move_dead_zone_weight)
                    * move_dead_zone_penalty(y, u))
    l_pair = torch.zeros(n_graphs, dtype=u.dtype, device=u.device)
    if pi is not None and int(pi.numel()):
        direction = pair_unit_vectors(pos.to(u.device).to(u.dtype),
                                      key_index.to(u.device), pi)
        dj = (direction * (u[pi[1]] - u[pi[0]])).sum(dim=-1)
        dy = (direction * (y[pi[1]] - y[pi[0]])).sum(dim=-1)
        pair_h = radial_huber(((dj - dy).abs() / D0_NORMALIZATION).to(u.dtype))
        pair_frame = atom_frame[pi[0]]
        pair_sum = torch.zeros(n_graphs, dtype=u.dtype, device=u.device)
        pair_sum = pair_sum.index_add(0, pair_frame, pair_h)
        pair_cnt = torch.zeros(n_graphs, dtype=u.dtype, device=u.device)
        pair_cnt = pair_cnt.index_add(
            0, pair_frame, torch.ones_like(pair_h))
        l_pair = pair_sum / pair_cnt.clamp(min=1.0)
    cosine = soft_cosine(u, y).to(dtype=u.dtype)
    gate = (y.norm(dim=-1) > COS_ACTIVE_THRESHOLD).to(u.dtype)
    cos_w = atom_w * gate
    num = torch.zeros(n_graphs, dtype=u.dtype, device=u.device).index_add(
        0, atom_frame, cos_w * (1.0 - cosine))
    den = torch.zeros(n_graphs, dtype=u.dtype, device=u.device).index_add(
        0, atom_frame, cos_w)
    l_cos = torch.where(den > 0.0, num / den.clamp(min=1e-8),
                        torch.zeros_like(num))
    frames = (l_atom + LAMBDA_PAIR * l_pair + float(lambda_cos) * l_cos
              + dead_penalty)
    denom = w_batch.sum().clamp(min=1e-12)
    total = (frames * w_batch).sum() / denom
    _require(bool(torch.isfinite(total)), "V661_LOSS_NONFINITE", "MOVE loss")
    return {
        "loss": total, "l_move": total,
        "l_atom": (l_atom * w_batch).sum() / denom,
        "l_pair": (l_pair * w_batch).sum() / denom,
        "l_cos": (l_cos * w_batch).sum() / denom,
        "n_frames": int(active.sum()), "lambda_pair": LAMBDA_PAIR,
        "lambda_cos": float(lambda_cos), "track": "move"}
