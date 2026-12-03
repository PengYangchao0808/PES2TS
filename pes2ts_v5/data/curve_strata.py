"""``v541_curve_stratified_v1`` — frozen 8 curves × 4 frames (2+2) sampler.

The strata index / classification lives in
:mod:`pes2ts_v5.data.curve_strata_index`; this module owns the per-update draw,
the curve-level pool split and the schedule hash chain, and re-exports the
index surface so ``from pes2ts_v5.data.curve_strata import ...`` stays stable.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from pes2ts_v5.data.curve_strata_index import (
    BATCH_CURVES,
    DIRECTIONS,
    FRAMES_PER_CURVE,
    SALT_BATCH,
    SAMPLER_ID,
    SAMPLER_SPEC,
    SCHEDULE_CHAIN_LABEL,
    STRATA_ORDER,
    CurveStrataMeta,
    StrataError,
    StrataIndex,
    _record_fields,
    _require,
    classify_stratum,
    curve_strata_meta,
    sampler_spec_sha256,
    update_rng,
)


@dataclass(frozen=True, slots=True)
class StrataSlot:
    """ONE frame slot of one curve's 4-slot group."""

    curve_id: str
    direction: str
    stratum: str
    position: int
    source: str


@dataclass(frozen=True, slots=True)
class StrataBatch:
    """One update's sampled positions plus fallback accounting."""

    positions: tuple[int, ...]
    slots: tuple[StrataSlot, ...]
    chosen_curves: tuple[str, ...]
    fallback_counts: Mapping[str, int]


def draw_curve_batch(index: StrataIndex, *, rng: np.random.RandomState,
                     batch_curves: int = BATCH_CURVES) -> StrataBatch:
    """One 8×4 stratified batch (frozen RNG consumption order)."""
    curves = index.curves
    _require(bool(curves), "SAMPLER_CURVES_EMPTY", "no train curves")
    n_curves = int(batch_curves)
    chosen = [str(c) for c in np.atleast_1d(
        rng.choice(curves, size=n_curves, replace=len(curves) < n_curves))]
    slots: list[StrataSlot] = []
    fallback = {"forward": 0, "reverse": 0, "total": 0}
    for cid in chosen:
        pick = rng.choice(list(STRATA_ORDER), size=2, replace=False)
        forward_strata = {str(s) for s in np.atleast_1d(pick)}
        for direction in DIRECTIONS:
            if direction == "forward":
                assigned = [s for s in STRATA_ORDER if s in forward_strata]
            else:
                assigned = [s for s in STRATA_ORDER if s not in forward_strata]
            for stratum in assigned:
                pool = index.pools.get((cid, direction, stratum))
                if pool:
                    source, draw_from = "stratum", pool
                else:
                    source = "fallback"
                    draw_from = index.dir_pools.get((cid, direction))
                    if not draw_from:
                        raise StrataError(
                            "SAMPLER_DIRECTION_POOL_EMPTY",
                            f"curve {cid!r} has no {direction} frames in the "
                            "train pool (no silent direction rebalance)")
                    fallback[direction] += 1
                    fallback["total"] += 1
                position = int(np.atleast_1d(
                    rng.choice(draw_from, size=1, replace=False))[0])
                slots.append(StrataSlot(cid, direction, stratum, position,
                                        source))
    return StrataBatch(tuple(slot.position for slot in slots), tuple(slots),
                       tuple(chosen), fallback)


def curve_batch_positions(index: StrataIndex, *, rng: np.random.RandomState,
                          batch_curves: int = BATCH_CURVES,
                          counters: dict[str, int] | None = None) -> list[int]:
    """Dataset positions of one update (thin legacy-style wrapper)."""
    batch = draw_curve_batch(index, rng=rng, batch_curves=batch_curves)
    if counters is not None:
        for key, value in batch.fallback_counts.items():
            counters[key] = int(counters.get(key, 0)) + int(value)
    return list(batch.positions)


def v53mp_pool_split(records: Sequence[Any], *, pool_curve_ids: Sequence[str],
                     seed: int, inner_val_fraction: float = 0.2
                     ) -> tuple[list[int], list[int]]:
    """Curve-level seeded train/inner-val split of a pool (frozen rule)."""
    pool_ids = {str(c) for c in pool_curve_ids}
    _require(bool(pool_ids), "POOL_EMPTY", "pool_curve_ids is empty")
    pool_positions = [i for i, record in enumerate(records)
                      if _record_fields(record)[0] in pool_ids]
    _require(bool(pool_positions), "POOL_EMPTY", "no records for the pool")
    curves = sorted({_record_fields(records[p])[0] for p in pool_positions})
    _require(len(curves) >= 2, "SPLIT_CURVES",
             f"need >=2 pool curves, got {len(curves)}")
    rng = np.random.RandomState(int(seed) ^ 0x5EED53)
    shuffled = list(curves)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(float(inner_val_fraction) * len(shuffled))))
    n_val = min(n_val, len(shuffled) - 1)
    val_curves = set(shuffled[:n_val])
    train = [p for p in pool_positions
             if _record_fields(records[p])[0] not in val_curves]
    val = [p for p in pool_positions
           if _record_fields(records[p])[0] in val_curves]
    return sorted(train), sorted(val)


class BatchScheduleHasher:
    """sha256 chain over every update's batch positions (resume continuity)."""

    def __init__(self) -> None:
        self._chain = hashlib.sha256(SCHEDULE_CHAIN_LABEL).digest()
        self._last_update: int | None = None
        self._records = 0

    @property
    def chain_sha256(self) -> str:
        return self._chain.hex()

    @property
    def last_update(self) -> int | None:
        return self._last_update

    @property
    def records(self) -> int:
        return self._records

    def record(self, update: int, positions: Sequence[int]) -> str:
        u = int(update)
        _require(u >= 0, "SCHEDULE_UPDATE_INVALID", f"update {u}")
        if self._last_update is not None:
            _require(u == self._last_update + 1, "SCHEDULE_NONCONTIGUOUS",
                     f"expected {self._last_update + 1}, got {u}")
        pos = np.asarray(list(positions), dtype="<i8")
        h = hashlib.sha256()
        h.update(self._chain)
        h.update(b"|update|")
        h.update(struct.pack("<q", u))
        h.update(struct.pack("<Q", int(pos.size)))
        h.update(pos.tobytes())
        self._chain = h.digest()
        self._last_update = u
        self._records += 1
        return self.chain_sha256

    def state_dict(self) -> dict[str, Any]:
        return {"sampler_id": SAMPLER_ID,
                "spec_sha256": sampler_spec_sha256(),
                "last_update": self._last_update,
                "chain_sha256": self.chain_sha256,
                "records": self._records}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "BatchScheduleHasher":
        ok = (state.get("sampler_id") == SAMPLER_ID
              and state.get("spec_sha256") == sampler_spec_sha256())
        if not ok:
            raise StrataError("SCHEDULE_STATE_INVALID",
                              "state identity mismatch")
        out = cls()
        chain = bytes.fromhex(str(state["chain_sha256"]))
        _require(len(chain) == 32, "SCHEDULE_STATE_INVALID", "malformed chain")
        out._chain = chain
        out._last_update = None if state.get("last_update") is None \
            else int(state["last_update"])
        out._records = int(state.get("records", 0))
        return out


__all__ = [
    "BATCH_CURVES", "BatchScheduleHasher", "CurveStrataMeta", "DIRECTIONS",
    "FRAMES_PER_CURVE", "SAMPLER_ID", "SAMPLER_SPEC", "SALT_BATCH",
    "STRATA_ORDER", "StrataBatch", "StrataError", "StrataIndex", "StrataSlot",
    "classify_stratum", "curve_batch_positions", "curve_strata_meta",
    "draw_curve_batch", "sampler_spec_sha256", "update_rng", "v53mp_pool_split",
]
