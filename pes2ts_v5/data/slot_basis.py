"""Slot basis derivation (intent K/M axes + key_v channels 1..7), numpy only.

Split out of :mod:`pes2ts_v5.data.dual_decoder_slots` (350-line gate) and
re-exported there.  Torch-free by design: the data zone computes these arrays
and W1 consumes them without importing ``pes2ts_v5``.
"""

from __future__ import annotations

from typing import Final, Mapping, Sequence

import numpy as np

KEY_BASIS_CHANNELS: Final[tuple[str, ...]] = (
    "breaking", "forming", "unchanged_covalent", "spatial_kappa",
    "critical_pair", "distance_weighted", "key_centroid")
KEY_BASIS_CH0_REQUIRES_U0: Final[bool] = True
EDGE_PACK_IS_SPATIAL: Final[int] = 12
EDGE_PACK_COVALENT_UNION: Final[int] = 13
EDGE_PACK_AROMATIC_UNION: Final[int] = 14
EDGE_PACK_DIM: Final[int] = 17
UNIT_DENOM_EPS: Final[float] = 0.1
KEY_V_SPATIAL_MU: Final[float] = 3.0
KEY_V_SPATIAL_SIGMA: Final[float] = 1.0
KEY_V_DISTANCE_NORM: Final[float] = 4.0
_DENOM_FLOOR: Final[float] = 1e-12


class SlotError(ValueError):
    """Typed refusal of the slot derivation."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)


def intent_key_rows(pair_orders: Mapping[tuple[int, int], tuple[float, float]],
                    cv_coordinates: Sequence[Sequence[int]] = (),
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The frozen K/M axes of one directed intent.

    Args:
        pair_orders: ``{(i, j): (B_src, B_tgt)}`` over the union of the
            ``G_src``/``G_tgt`` bonds (unordered canonical pairs).
        cv_coordinates: ``cv_spec.coordinates`` pairs (optional).

    Returns ``(key_node_rows, event_pair_key_slots, event_sign, event_delta_b)``
    where the key rows are sorted ascending (frozen ``key_rows()``) and the
    event pairs are the changed pairs in canonical ``i < j`` order.
    """
    changed: dict[tuple[int, int], float] = {}
    key_atoms: set[int] = set()
    for (i, j), (b_src, b_tgt) in sorted(pair_orders.items()):
        a, b = (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))
        delta = float(b_tgt) - float(b_src)
        if delta != 0.0:
            changed[(a, b)] = delta
            key_atoms.update((a, b))
    for pair in cv_coordinates or ():
        i, j = int(pair[0]), int(pair[1])
        key_atoms.update((i, j))
    if not key_atoms:
        raise SlotError("SLOT_KEY_SET_EMPTY",
                        "intent yields no key atoms (no changed bond / CV atom)")
    key_rows = np.asarray(sorted(key_atoms), dtype=np.int64)
    node_to_slot = {int(node): slot for slot, node in enumerate(key_rows)}
    event_pairs = sorted(changed)
    if not event_pairs:
        raise SlotError("SLOT_EVENT_SET_EMPTY",
                        "intent yields no changed event pair")
    pairs = np.asarray([[node_to_slot[a], node_to_slot[b]]
                        for a, b in event_pairs], dtype=np.int64)
    deltas = np.asarray([changed[pair] for pair in event_pairs],
                        dtype=np.float64)
    return key_rows, pairs, np.sign(deltas).astype(np.float64), deltas



def _safe_div(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    keep = np.abs(denominator) > _DENOM_FLOOR
    safe = np.maximum(np.abs(denominator), _DENOM_FLOOR)
    out = numerator / safe.reshape((-1,) + (1,) * (numerator.ndim - 1))
    return np.where(keep.reshape((-1,) + (1,) * (numerator.ndim - 1)),
                    out, np.zeros_like(out))


def _edge_weighted(unit: np.ndarray, weights: np.ndarray, dst_slot: np.ndarray,
                   mask: np.ndarray, n_keys: int) -> np.ndarray:
    keep = mask & (dst_slot >= 0)
    numerator = np.zeros((n_keys, 3), dtype=np.float64)
    denominator = np.zeros(n_keys, dtype=np.float64)
    if bool(keep.any()):
        index = dst_slot[keep]
        np.add.at(numerator, index, unit[keep] * weights[keep][:, None])
        np.add.at(denominator, index, weights[keep])
    return _safe_div(numerator, denominator)


def key_basis_channels(
        pos: np.ndarray, key_node_rows: np.ndarray,
        edge_index: np.ndarray, edge_attr: np.ndarray,
        delta_b_intent: np.ndarray, abs_delta: np.ndarray,
        event_pair_key_slots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Channels 1..7 of the frozen ``key_v`` basis (numpy, deterministic).

    Returns ``(key_basis [K,7,3] float32, key_basis_mask [K,7] bool)``.  A
    channel whose denominator is zero is the exact zero vector and its mask is
    False (frozen §5.3 zero-denominator policy).
    """
    pos = np.asarray(pos, dtype=np.float64)
    key_rows = np.asarray(key_node_rows, dtype=np.int64)
    edge_index = np.asarray(edge_index, dtype=np.int64)
    edge_attr = np.asarray(edge_attr, dtype=np.float64)
    n_keys = int(key_rows.shape[0])
    if edge_attr.ndim != 2 or int(edge_attr.shape[1]) < EDGE_PACK_DIM:
        raise SlotError("SLOT_EDGE_ATTR_SHAPE",
                        f"edge_attr must be [E,{EDGE_PACK_DIM}], got "
                        f"{list(edge_attr.shape)}")
    node_key_slot = np.full(int(pos.shape[0]), -1, dtype=np.int64)
    node_key_slot[key_rows] = np.arange(n_keys, dtype=np.int64)
    src, dst = edge_index[0], edge_index[1]
    difference = pos[src] - pos[dst]
    distance = np.linalg.norm(difference, axis=-1)
    unit = difference / (distance[:, None] + UNIT_DENOM_EPS)
    dst_slot = node_key_slot[dst]
    delta_b = np.asarray(delta_b_intent, dtype=np.float64)
    abs_delta = np.asarray(abs_delta, dtype=np.float64)
    covalent = edge_attr[:, EDGE_PACK_COVALENT_UNION] > 0.5
    spatial = edge_attr[:, EDGE_PACK_IS_SPATIAL] > 0.5
    channels = [
        _edge_weighted(unit, abs_delta, dst_slot, delta_b < 0, n_keys),
        _edge_weighted(unit, abs_delta, dst_slot, delta_b > 0, n_keys),
        _edge_weighted(unit, np.ones_like(distance), dst_slot,
                       (delta_b == 0) & covalent, n_keys),
        _edge_weighted(
            unit, np.exp(-((distance - KEY_V_SPATIAL_MU)
                           / KEY_V_SPATIAL_SIGMA) ** 2), dst_slot, spatial,
            n_keys),
        _critical_pair_direction(pos, key_rows, event_pair_key_slots,
                                 delta_b, n_keys),
        _edge_weighted(unit, distance / KEY_V_DISTANCE_NORM, dst_slot,
                       np.ones_like(distance, dtype=bool), n_keys),
        _centroid_direction(pos, key_rows, n_keys),
    ]
    basis = np.stack(channels, axis=1).astype(np.float32)
    mask = np.linalg.norm(basis.astype(np.float64), axis=-1) > _DENOM_FLOOR
    if basis.shape != (n_keys, len(KEY_BASIS_CHANNELS), 3):
        raise SlotError("SLOT_KEY_BASIS_SHAPE", f"got {list(basis.shape)}")
    return basis, mask


def _critical_pair_direction(pos, key_rows, event_pair_key_slots, delta_b,
                             n_keys: int) -> np.ndarray:
    key_pos = pos[np.asarray(key_rows, dtype=np.int64)]
    pairs = np.asarray(event_pair_key_slots, dtype=np.int64)
    channels = {}
    for row in range(int(pairs.shape[0])):
        i, j = int(pairs[row, 0]), int(pairs[row, 1])
        sign = float(np.sign(delta_b[row])) if row < len(delta_b) else 0.0
        channels.setdefault(i, []).append(
            sign * (_unit(key_pos[j] - key_pos[i])))
        channels.setdefault(j, []).append(
            sign * (_unit(key_pos[i] - key_pos[j])))
    out = np.zeros((n_keys, 3), dtype=np.float64)
    for slot, vectors in channels.items():
        out[slot] = np.mean(np.stack(vectors), axis=0)
    return out


def _centroid_direction(pos, key_rows, n_keys: int) -> np.ndarray:
    key_pos = pos[np.asarray(key_rows, dtype=np.int64)]
    if n_keys < 2:
        return np.zeros((n_keys, 3), dtype=np.float64)
    delta = key_pos.mean(axis=0)[None, :] - key_pos
    # remove each atom's own contribution: mean of the OTHER keys
    delta = (key_pos.sum(axis=0)[None, :] - key_pos) / float(n_keys - 1) \
        - key_pos
    return np.stack([_unit(vector) for vector in delta])


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= _DENOM_FLOOR:
        return np.zeros(3, dtype=np.float64)
    return vector / (norm + UNIT_DENOM_EPS)
