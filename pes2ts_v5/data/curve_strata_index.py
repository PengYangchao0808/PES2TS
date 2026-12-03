"""Strata index / classification for the frozen curve-stratified sampler.

Ported from the frozen V5.4.3 ``offline/training/v541_strata.py`` sampling
algorithm and the ``v53mp_pool_split`` rule: per update, draw 8 curves, assign
two of the four strata (fixed order ``start, pre_TS, post_TS, endpoint``) to
forward and the other two to reverse, then draw ONE frame per (curve,
direction, stratum) from the prebuilt pool.  Empty strata fall back inside the
same curve/direction pool; a missing direction pool is a typed refusal (never a
silent direction rebalance).  RNG is a pure function of ``(seed, update, salt)``
so a restart reproduces the exact sample chain.

This module owns sampling only (no trainer, no model, no data reading).

Strata are intent-relative and structural: forward start = first canonical path
node, forward endpoint = last; the reverse direction mirrors them; a TS row is
``pre_TS`` under both directions (the one frozen non-mirrored case).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Final, Mapping, Sequence

import numpy as np

SAMPLER_ID: Final[str] = "v541_curve_stratified_v1"
STRATA_ORDER: Final[tuple[str, ...]] = ("start", "pre_TS", "post_TS", "endpoint")
DIRECTIONS: Final[tuple[str, ...]] = ("forward", "reverse")
BATCH_CURVES: Final[int] = 8
FRAMES_PER_CURVE: Final[int] = 4
SALT_BATCH: Final[int] = 0
SCHEDULE_CHAIN_LABEL: Final[bytes] = (
    b"v541_curve_stratified_v1|batch_schedule_chain|v1")
POOL_HASH_LABEL: Final[bytes] = b"pesn_v541_strata_pool_v1|"

SAMPLER_SPEC: Final[dict[str, Any]] = {
    "schema": "pesn_v541_sampler_spec_v1",
    "sampler_id": SAMPLER_ID,
    "batch_shape": {"batch_curves": 8, "frames_per_curve": 4,
                    "batch_frames": 32,
                    "direction_slots_per_curve": {"forward": 2, "reverse": 2}},
    "strata": {"order": list(STRATA_ORDER),
               "ts_row": "ts_row -> pre_TS under BOTH directions",
               "class_priority": ["endpoint", "start", "TS_row", "pre_TS",
                                  "post_TS"],
               "intent_mirror": {"start": "endpoint", "endpoint": "start",
                                 "pre_TS": "post_TS", "post_TS": "pre_TS"}},
    "rng": {"protocol": "(seed, update, salt) pure function; salt=0",
            "consumption_order": [
                "choice(curves, 8, replace=len(curves)<8)",
                "per curve: choice(strata, 2, replace=False) -> forward",
                "other two strata (fixed order) -> reverse",
                "forward slots then reverse slots; one frame each"]},
    "empty_stratum": {"action": "seeded fallback in the same curve+direction",
                      "shrink_batch": False},
    "missing_direction_pool": {"action": "typed refusal",
                               "code": "SAMPLER_DIRECTION_POOL_EMPTY"},
    "ordering": {"curves": "string-sorted unique curve list",
                 "pools": "ascending positions", "batch": "chosen-curve order"},
}


class StrataError(RuntimeError):
    """Typed refusal of the stratified sampler."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)


def _require(cond: bool, code: str, detail: str) -> None:
    if not cond:
        raise StrataError(code, detail)


def sampler_spec_sha256() -> str:
    blob = json.dumps(SAMPLER_SPEC, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def update_rng(seed: int, update: int, salt: int = SALT_BATCH
               ) -> np.random.RandomState:
    """Frozen pure per-update RNG (identical to ``_update_rng``)."""
    key = (int(seed) * 1_000_003 + int(update) * 9_176
           + int(salt) * 7_919) % (2 ** 32)
    return np.random.RandomState(key)


@dataclass(frozen=True, slots=True)
class CurveStrataMeta:
    """Structural metadata one curve needs for stratification (no labels)."""

    curve_id: str
    n_nodes: int
    ts_index: int
    fwd_start_node: int
    fwd_end_node: int
    path_desc: bool


def curve_strata_meta(curve_id: str, row: Mapping[str, Any]) -> CurveStrataMeta:
    """Normalise a curve structural row (frozen endpoint/path-order rule)."""
    n_nodes = int(row["n_nodes"])
    ts_index = int(row["ts_index"])
    _require(n_nodes >= 1 and 0 <= ts_index < n_nodes, "STRATA_META_INVALID",
             f"curve {curve_id}: n_nodes/ts_index out of range")
    endpoint_a = int(row.get("endpoint_a_index", 0) or 0)
    endpoint_b = int(row.get("endpoint_b_index", "") or (n_nodes - 1))
    path_desc = endpoint_a > endpoint_b
    fwd_start, fwd_end = (n_nodes - 1, 0) if path_desc else (0, n_nodes - 1)
    return CurveStrataMeta(curve_id=str(curve_id), n_nodes=n_nodes,
                           ts_index=ts_index, fwd_start_node=fwd_start,
                           fwd_end_node=fwd_end, path_desc=path_desc)


def classify_stratum(node_index: int, direction: str,
                     meta: CurveStrataMeta) -> str:
    """ONE stratum per position — frozen priority, intent-relative."""
    node = int(node_index)
    _require(0 <= node < meta.n_nodes, "STRATA_NODE_RANGE",
             f"curve {meta.curve_id}: node {node} out of range")
    if direction == "forward":
        start, target = meta.fwd_start_node, meta.fwd_end_node
    elif direction == "reverse":
        start, target = meta.fwd_end_node, meta.fwd_start_node
    else:
        raise StrataError("STRATA_DIRECTION_INVALID", str(direction))
    ts = meta.ts_index
    if node == target:
        return "endpoint"
    if node == start:
        return "start"
    if node == ts:
        return "pre_TS"
    if min(start, ts) < node < max(start, ts):
        return "pre_TS"
    if min(ts, target) < node < max(ts, target):
        return "post_TS"
    raise StrataError("STRATA_UNCLASSIFIED",
                      f"curve {meta.curve_id}: node {node} ({direction})")


def _record_fields(record: Any) -> tuple[str, int, str]:
    """``(curve_id, node_index, direction)`` from a record or mapping row."""
    if isinstance(record, Mapping):
        direction = str(record.get("direction", "forward"))
        if direction in ("A", "B"):
            direction = "forward" if direction == "A" else "reverse"
        return (str(record["curve_id"]), int(record["node_index"]), direction)
    direction = str(getattr(record, "direction", "forward"))
    if direction in ("A", "B"):
        direction = "forward" if direction == "A" else "reverse"
    return (str(record.curve_id), int(record.node_index), direction)


class StrataIndex:
    """Prebuilt ``(curve, direction, stratum)`` pools over the train positions."""

    __slots__ = ("curves", "pools", "dir_pools", "meta", "pool_sha256",
                 "n_positions")

    def __init__(self, curves: list[str],
                 pools: dict[tuple[str, str, str], list[int]],
                 dir_pools: dict[tuple[str, str], list[int]],
                 meta: dict[str, CurveStrataMeta], pool_sha256: str,
                 n_positions: int) -> None:
        self.curves = curves
        self.pools = pools
        self.dir_pools = dir_pools
        self.meta = meta
        self.pool_sha256 = pool_sha256
        self.n_positions = int(n_positions)

    def curve_meta(self, curve_id: str) -> CurveStrataMeta:
        meta = self.meta.get(str(curve_id))
        if meta is None:
            raise StrataError("STRATA_CURVE_META_MISSING",
                              f"curve {curve_id!r} not indexed")
        return meta

    @classmethod
    def build(cls, records: Sequence[Any], indices: Sequence[int], *,
              curve_meta: Mapping[str, Any]) -> "StrataIndex":
        idx = np.sort(np.asarray([int(i) for i in indices], dtype=np.int64))
        n_total = len(records)
        if idx.size:
            _require(int(idx[0]) >= 0 and int(idx[-1]) < n_total,
                     "STRATA_POSITION_RANGE", "position outside the records")
        meta_cache: dict[str, CurveStrataMeta] = {}

        def meta_for(curve_id: str) -> CurveStrataMeta:
            cached = meta_cache.get(curve_id)
            if cached is not None:
                return cached
            raw = curve_meta.get(curve_id)
            _require(raw is not None, "STRATA_CURVE_META_MISSING",
                     f"curve {curve_id} missing from the structural table")
            meta = (raw if isinstance(raw, CurveStrataMeta)
                    else curve_strata_meta(curve_id, raw))
            meta_cache[curve_id] = meta
            return meta

        pools: dict[tuple[str, str, str], list[int]] = {}
        dir_pools: dict[tuple[str, str], list[int]] = {}
        for position in idx.tolist():
            curve_id, node, direction = _record_fields(records[position])
            stratum = classify_stratum(node, direction, meta_for(curve_id))
            pools.setdefault((curve_id, direction, stratum), []).append(position)
            dir_pools.setdefault((curve_id, direction), []).append(position)
        curves = sorted({cid for cid, _d, _s in pools})
        return cls(curves, pools, dir_pools, meta_cache,
                   _pool_sha256(curves, pools), len(idx))


def _pool_sha256(curves: Sequence[str],
                 pools: Mapping[tuple[str, str, str], Sequence[int]]) -> str:
    h = hashlib.sha256()
    h.update(POOL_HASH_LABEL)
    for cid in curves:
        raw = str(cid).encode("utf-8")
        h.update(len(raw).to_bytes(4, "little"))
        h.update(raw)
    strata_code = {name: i for i, name in enumerate(STRATA_ORDER)}
    direction_code = {name: i for i, name in enumerate(DIRECTIONS)}
    for key in sorted(pools):
        cid, direction, stratum = key
        h.update(b"|")
        raw = str(cid).encode("utf-8")
        h.update(len(raw).to_bytes(4, "little"))
        h.update(raw)
        h.update(bytes((direction_code[direction], strata_code[str(stratum)])))
        pos = np.asarray(pools[key], dtype="<i8")
        h.update(len(pos).to_bytes(8, "little"))
        h.update(pos.tobytes())
    return h.hexdigest()
