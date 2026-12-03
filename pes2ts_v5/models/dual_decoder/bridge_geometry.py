"""Frozen Bridge geometry: changed-pair reconstruction, ``key_v``/``pair_s``
and the key-key adjacency.

Split out of :mod:`pes2ts_v5.models.dual_decoder.latent_bridge` (350-line gate)
and re-exported there.  Every quantity is a deterministic function of the
forward view; ``pos`` is read only as a difference.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from pes2ts_v5.models.dual_decoder.bridge_spec import (
    EDGE_PACK_AROMATIC_UNION,
    EDGE_PACK_COVALENT_UNION,
    EDGE_PACK_IS_SPATIAL,
    FORWARD_VIEW_KEYS,
    KEY_V_DISTANCE_NORM,
    KEY_V_SPATIAL_MU,
    KEY_V_SPATIAL_SIGMA,
    PAIR_CV_BROADCAST_SLOTS,
    PAIR_RBF_CENTERS,
    PAIR_RBF_SIGMA,
    PAIR_S_DIM,
    REQUIRED_FORWARD_KEYS,
    UNIT_DENOM_EPS,
)
from pes2ts_v5.models.dual_decoder.records import (
    A_REF,
    KEY_V_CHANNELS,
    SUPERVISION_KEYS,
    DualDecoderError,
)

_DENOM_FLOOR = 1e-12


def _safe_div(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    keep = denominator.abs() > _DENOM_FLOOR
    safe = denominator.abs().clamp_min(_DENOM_FLOOR)
    return torch.where(keep.unsqueeze(-1), numerator / safe.unsqueeze(-1),
                       torch.zeros_like(numerator))


def _prefix_counts(assignment: torch.Tensor, n_graphs: int) -> torch.Tensor:
    if int(assignment.numel()) == 0:
        return torch.zeros(n_graphs, dtype=torch.int64)
    return torch.bincount(assignment.to(torch.int64), minlength=n_graphs)


def _ptr_from_counts(counts: torch.Tensor) -> torch.Tensor:
    ptr = torch.zeros(int(counts.numel()) + 1, dtype=torch.int64)
    if int(counts.numel()):
        ptr[1:] = torch.cumsum(counts, dim=0)
    return ptr


def _checked_view(forward_view: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    if not isinstance(forward_view, Mapping):
        raise DualDecoderError("V661_BRIDGE_VIEW", "forward_view must be a mapping")
    leaks = sorted(k for k in SUPERVISION_KEYS if k in forward_view)
    if leaks:
        raise DualDecoderError(
            "V661_SUPERVISION_LEAK",
            f"LatentBridge received supervision keys {leaks}; the changed-pair "
            "set is reconstructed from the forward edges")
    extra = sorted(set(forward_view) - set(FORWARD_VIEW_KEYS))
    if extra:
        raise DualDecoderError(
            "V661_BRIDGE_VIEW_LEAK", f"non-forward keys {extra}")
    missing = sorted(k for k in REQUIRED_FORWARD_KEYS if k not in forward_view)
    if missing:
        raise DualDecoderError(
            "V661_BRIDGE_MISSING_KEY", f"forward_view is missing {missing}")
    view = {k: forward_view[k] for k in REQUIRED_FORWARD_KEYS}
    for key in ("z", "graph_index", "key_index", "edge_index"):
        view[key] = view[key].long()
    for key in ("pos", "intent_role", "edge_attr", "b_src", "b_tgt",
                "delta_b_intent", "abs_delta", "is_changed",
                "cv_target_delta", "signed_intent"):
        view[key] = view[key].to(torch.float32)
    return view


def _reconstruct(view: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Reconstruct the canonical changed K-pair set from the forward edges (F2)."""
    pos = view["pos"]
    graph_index = view["graph_index"]
    key_index_raw = view["key_index"]
    n_nodes = int(pos.shape[0])
    n_keys = int(key_index_raw.numel())
    if n_keys == 0:
        raise DualDecoderError(
            "V661_BRIDGE_NO_KEYS", "each graph must carry at least 1 key")
    key_graph_raw = graph_index[key_index_raw]
    permutation = torch.argsort(key_graph_raw, stable=True)
    key_index = key_index_raw[permutation]
    key_graph = key_graph_raw[permutation]
    node_key_slot = torch.full((n_nodes,), -1, dtype=torch.int64)
    node_key_slot[key_index] = torch.arange(n_keys, dtype=torch.int64)
    edge_index = view["edge_index"]
    src, dst = edge_index[0], edge_index[1]
    src_slot = node_key_slot[src]
    dst_slot = node_key_slot[dst]
    both_key = (src_slot >= 0) & (dst_slot >= 0)
    mask = both_key & (view["is_changed"] > 0)
    delta_all = view["delta_b_intent"][mask]
    attr_all = view["edge_attr"][mask]
    slot_lo = torch.minimum(src_slot[mask], dst_slot[mask])
    slot_hi = torch.maximum(src_slot[mask], dst_slot[mask])
    if int(slot_lo.numel()):
        canonical = slot_lo * n_keys + slot_hi
        unique, inverse = torch.unique(canonical, sorted=True, return_inverse=True)
        n_pairs = int(unique.numel())
        order = torch.argsort(inverse, stable=True)
        sorted_inverse = inverse[order]
        first = torch.ones_like(sorted_inverse, dtype=torch.bool)
        if n_pairs > 1:
            first[1:] = sorted_inverse[1:] != sorted_inverse[:-1]
        representative = order[first]
        if int(slot_lo.numel()) > n_pairs:
            ones = torch.ones_like(delta_all)
            counts = torch.zeros(n_pairs).index_add(0, inverse, ones)
            totals = torch.zeros(n_pairs).index_add(0, inverse, delta_all)
            means = totals / counts.clamp_min(1.0)
            spread = torch.zeros(n_pairs).index_add(
                0, inverse, (delta_all - means[inverse]).abs())
            if bool(((counts > 1.0) & (spread > 1e-6)).any()):
                raise DualDecoderError(
                    "V661_BRIDGE_PAIR_DELTA_CONFLICT",
                    "inconsistent delta_b_intent for one unordered key pair")
        pair_lo = unique // n_keys
        pair_hi = unique % n_keys
        pair_graph = key_graph[pair_lo]
        graph_order = torch.argsort(pair_graph, stable=True)
        pair_key_slots = torch.stack(
            [pair_lo[graph_order], pair_hi[graph_order]], dim=0)
        pair_graph = pair_graph[graph_order]
        delta_b = delta_all[representative][graph_order]
        abs_delta = view["abs_delta"][mask][representative][graph_order]
        b_src = view["b_src"][mask][representative][graph_order]
        b_tgt = view["b_tgt"][mask][representative][graph_order]
        attr_p = attr_all[representative][graph_order]
        is_covalent = attr_p[:, EDGE_PACK_COVALENT_UNION]
        is_aromatic = attr_p[:, EDGE_PACK_AROMATIC_UNION]
        is_spatial = attr_p[:, EDGE_PACK_IS_SPATIAL]
    else:
        n_pairs = 0
        pair_key_slots = torch.zeros(2, 0, dtype=torch.int64)
        pair_graph = torch.zeros(0, dtype=torch.int64)
        delta_b = abs_delta = b_src = b_tgt = torch.zeros(0)
        is_covalent = is_aromatic = is_spatial = torch.zeros(0)
    return {
        "key_index": key_index, "key_graph": key_graph,
        "key_permutation": permutation, "node_key_slot": node_key_slot,
        "pair_key_slots": pair_key_slots, "pair_graph": pair_graph,
        "delta_b": delta_b, "abs_delta": abs_delta, "b_src": b_src,
        "b_tgt": b_tgt, "is_covalent": is_covalent,
        "is_aromatic": is_aromatic, "is_spatial": is_spatial,
        "n_pairs": n_pairs, "n_keys": n_keys,
    }


def _edge_weighted(unit: torch.Tensor, weights: torch.Tensor,
                   dst_slot: torch.Tensor, mask: torch.Tensor,
                   n_keys: int) -> torch.Tensor:
    keep = mask & (dst_slot >= 0)
    numerator = torch.zeros(n_keys, 3, dtype=unit.dtype)
    denominator = torch.zeros(n_keys, dtype=unit.dtype)
    if bool(keep.any()):
        index = dst_slot[keep]
        numerator = numerator.index_add(0, index,
                                        unit[keep] * weights[keep].unsqueeze(-1))
        denominator = denominator.index_add(0, index, weights[keep])
    return _safe_div(numerator, denominator)


def _key_v(view: Mapping[str, torch.Tensor], u0: torch.Tensor,
           pairs: Mapping[str, Any], n_graphs: int) -> torch.Tensor:
    pos = view["pos"]
    key_index = pairs["key_index"]
    n_keys = int(key_index.numel())
    edge_index = view["edge_index"]
    attr = view["edge_attr"]
    delta_b = view["delta_b_intent"]
    abs_delta = view["abs_delta"]
    dst_slot = pairs["node_key_slot"][edge_index[1]]
    difference = pos[edge_index[0]] - pos[edge_index[1]]
    distance = difference.norm(dim=-1)
    unit = difference / (distance.unsqueeze(-1) + UNIT_DENOM_EPS)
    covalent = attr[:, EDGE_PACK_COVALENT_UNION] > 0.5
    spatial = attr[:, EDGE_PACK_IS_SPATIAL] > 0.5
    every_edge = torch.ones_like(distance, dtype=torch.bool)
    channels = [u0 / float(A_REF)]
    channels.append(_edge_weighted(unit, abs_delta, dst_slot,
                                   delta_b < 0, n_keys))
    channels.append(_edge_weighted(unit, abs_delta, dst_slot,
                                   delta_b > 0, n_keys))
    channels.append(_edge_weighted(unit, torch.ones_like(distance), dst_slot,
                                   (delta_b == 0) & covalent, n_keys))
    channels.append(_edge_weighted(
        unit, torch.exp(-((distance - KEY_V_SPATIAL_MU)
                          / KEY_V_SPATIAL_SIGMA) ** 2), dst_slot, spatial,
        n_keys))
    # ch5: critical-pair direction (changed K pairs).
    key_pos = pos[key_index]
    empty = torch.zeros(n_keys, 3, dtype=torch.float32)
    if pairs["n_pairs"]:
        lo, hi = pairs["pair_key_slots"][0], pairs["pair_key_slots"][1]
        sign = torch.sign(pairs["delta_b"])
        vectors = torch.cat([key_pos[hi] - key_pos[lo],
                             key_pos[lo] - key_pos[hi]], dim=0)
        vectors = vectors / (vectors.norm(dim=-1, keepdim=True)
                             + UNIT_DENOM_EPS)
        vectors = vectors * torch.cat([sign, sign], dim=0).unsqueeze(-1)
        index = torch.cat([lo, hi], dim=0)
        numerator = torch.zeros_like(empty).index_add(0, index, vectors)
        denominator = torch.zeros(n_keys).index_add(
            0, index, torch.ones_like(index, dtype=torch.float32))
        channels.append(_safe_div(numerator, denominator))
    else:
        channels.append(empty)
    channels.append(_edge_weighted(unit, distance / KEY_V_DISTANCE_NORM,
                                   dst_slot, every_edge, n_keys))
    # ch7: direction to the other keys' centroid (same graph).
    key_graph = pairs["key_graph"]
    g_sum = torch.zeros(n_graphs, 3).index_add(0, key_graph, key_pos)
    counts = torch.zeros(n_graphs).index_add(
        0, key_graph, torch.ones(n_keys))
    other_sum = g_sum[key_graph] - key_pos
    other_count = counts[key_graph] - 1.0
    has_other = other_count > 0.0
    mean_other = other_sum / other_count.clamp_min(1.0).unsqueeze(-1)
    delta = torch.where(has_other.unsqueeze(-1), mean_other - key_pos,
                        torch.zeros_like(key_pos))
    channels.append(delta / (delta.norm(dim=-1, keepdim=True)
                             + UNIT_DENOM_EPS))
    key_v = torch.stack(channels, dim=1)
    if tuple(key_v.shape) != (n_keys, KEY_V_CHANNELS, 3):
        raise DualDecoderError(
            "V661_KEY_V_SHAPE", f"key_v shape {list(key_v.shape)}")
    return key_v


def _pair_s(view: Mapping[str, torch.Tensor], key_s: torch.Tensor,
            pairs: Mapping[str, Any], w_fixed: torch.Tensor) -> torch.Tensor:
    n_pairs = int(pairs["n_pairs"])
    if n_pairs == 0:
        return torch.zeros(0, PAIR_S_DIM)
    key_pos = view["pos"][pairs["key_index"]]
    numbers = view["z"].to(torch.float32)[pairs["key_index"]]
    lo, hi = pairs["pair_key_slots"][0], pairs["pair_key_slots"][1]
    difference = key_pos[lo] - key_pos[hi]
    distance = difference.norm(dim=-1)
    centers = torch.tensor(PAIR_RBF_CENTERS, dtype=torch.float32)
    rbf12 = torch.exp(-0.5 * ((distance.unsqueeze(-1) - centers.unsqueeze(0))
                              / PAIR_RBF_SIGMA) ** 2)
    delta_z = (numbers[lo] - numbers[hi]) / 10.0
    role = view["intent_role"][pairs["key_index"]]
    ones = torch.ones(n_pairs, 1)
    pair_graph = pairs["pair_graph"]
    cv_delta = view["cv_target_delta"]
    signed = view["signed_intent"]
    cv_slots = min(int(cv_delta.shape[1]), PAIR_CV_BROADCAST_SLOTS)
    cv_broadcast = torch.zeros(n_pairs, PAIR_CV_BROADCAST_SLOTS)
    cv_broadcast[:, :cv_slots] = cv_delta[pair_graph, :cv_slots]
    sketch = torch.matmul(key_s[lo] - key_s[hi], w_fixed.t())
    segments = (
        ("bond_orders", torch.cat([
            pairs["b_src"].unsqueeze(-1), pairs["b_tgt"].unsqueeze(-1),
            pairs["delta_b"].unsqueeze(-1), pairs["abs_delta"].unsqueeze(-1),
            ones, pairs["is_covalent"].unsqueeze(-1)], dim=-1)),
        ("flags", torch.cat([pairs["is_aromatic"].unsqueeze(-1),
                             pairs["is_spatial"].unsqueeze(-1)], dim=-1)),
        ("rbf12", rbf12),
        ("geometry", torch.cat([distance.unsqueeze(-1),
                                1.0 / (distance.unsqueeze(-1) + 1.0),
                                delta_z.unsqueeze(-1),
                                delta_z.abs().unsqueeze(-1)], dim=-1)),
        ("role_i", torch.cat([role[lo], ones], dim=-1)),
        ("role_j", torch.cat([role[hi], ones], dim=-1)),
        ("graph", torch.cat([signed[pair_graph].unsqueeze(-1),
                             cv_delta.norm(dim=-1)[pair_graph].unsqueeze(-1),
                             cv_broadcast], dim=-1)),
        ("sketch", sketch),
    )
    pair_s = torch.cat([block for _name, block in segments], dim=-1)
    if tuple(pair_s.shape) != (n_pairs, PAIR_S_DIM):
        raise DualDecoderError(
            "V661_PAIR_S_SHAPE", f"pair_s shape {list(pair_s.shape)}")
    return pair_s
