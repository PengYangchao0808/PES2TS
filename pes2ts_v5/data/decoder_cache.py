"""Frame context cache + context concatenation (V5.4.3 §5.7 semantics).

Ported from the frozen ``offline/data/v543_feature_cache.py`` cache layer only
(``CacheIdentity`` / ``FrameRecord`` / bounded ``PacketCache`` /
``split_context_by_graph`` / ``concat_contexts``).  The QC sidecar is cached
separately and is *not* part of the geometry identity: a geometry hit reused
with a different QC schema/source must still reattach its own QC view (design
§2/§4), so the cache identity never contains a QC field.

No training loop, no data reading: the cache is a pure in-memory LRU owned by
the trainer; a geometry cache miss is built once by the encoder+bridge path.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Final

import torch

from pes2ts_v5.models.dual_decoder.contracts import (
    PRECISION_VERSION,
    DecoderContextV1,
    DualDecoderError,
)
from pes2ts_v5.models.dual_decoder.latent_bridge import (
    BRIDGE_SPEC_SHA256,
    canonical_sha256,
)

CACHE_KEY_FIELDS: Final[tuple[str, ...]] = (
    "encoder_ckpt_sha256", "bridge_spec_sha256", "input_feature_sha256",
    "source_frame_identity", "precision_version", "code_fingerprint")


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    """Six-component frozen §5.7 cache identity (never contains a label)."""

    encoder_ckpt_sha256: str
    bridge_spec_sha256: str = BRIDGE_SPEC_SHA256
    input_feature_sha256: str = ""
    source_frame_identity: str = ""
    precision_version: str = PRECISION_VERSION
    code_fingerprint: str = ""

    def __post_init__(self) -> None:
        for name in CACHE_KEY_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise DualDecoderError(
                    "V661_CACHE_IDENTITY",
                    f"cache key component {name!r} must be a non-empty string "
                    "(an incomplete identity must rebuild, never collide)")

    @property
    def cache_key(self) -> str:
        return "|".join(str(getattr(self, name)) for name in CACHE_KEY_FIELDS)

    def sha256(self) -> str:
        return canonical_sha256(
            {name: getattr(self, name) for name in CACHE_KEY_FIELDS})


def frame_cache_key(identity: CacheIdentity, *, curve_id: str, node_index: int,
                    intent_id: Any, d0: float, split: str = "") -> str:
    """Per-frame §5.7 key = frame identity + the run-level identity."""
    frame_identity = canonical_sha256({
        "curve_id": str(curve_id), "node_index": int(node_index),
        "intent_id": intent_id, "d0": float(d0)})
    return f"{identity.cache_key}|frame:{frame_identity}"


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """One cached per-frame context plus its structural metadata."""

    frame_key: str
    context: DecoderContextV1
    curve_id: str
    node_index: int
    intent_id: int
    split: str = ""
    stratum: str = ""
    label_status: str = ""


class PacketCache:
    """Bounded LRU cache of :class:`FrameRecord` (frozen semantics)."""

    def __init__(self, capacity: int = 20_000) -> None:
        if int(capacity) < 1:
            raise DualDecoderError(
                "V661_CACHE_CAPACITY", f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self._records: OrderedDict[str, FrameRecord] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._records)

    def get(self, frame_key: str) -> FrameRecord | None:
        record = self._records.get(str(frame_key))
        if record is None:
            self.misses += 1
            return None
        self._records.move_to_end(str(frame_key))
        self.hits += 1
        return record

    def put(self, frame_key: str, record: FrameRecord) -> FrameRecord:
        if record.frame_key != str(frame_key):
            raise DualDecoderError(
                "V661_CACHE_KEY", "record.frame_key must equal the cache key")
        self._records[str(frame_key)] = record
        self._records.move_to_end(str(frame_key))
        while len(self._records) > self.capacity:
            self._records.popitem(last=False)
        return record

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": (self.hits / total) if total else 0.0,
                "size": len(self._records), "capacity": self.capacity}

    def clear(self) -> None:
        self._records.clear()
        self.hits = self.misses = 0


def split_context_by_graph(ctx: DecoderContextV1) -> list[DecoderContextV1]:
    """Split a batched context into one single-graph context per graph."""
    if not isinstance(ctx, DecoderContextV1):
        raise DualDecoderError("V661_CACHE_CONTEXT", "expected DecoderContextV1")
    out: list[DecoderContextV1] = []
    for g in range(int(ctx.n_graphs)):
        key_lo, key_hi = int(ctx.key_ptr[g]), int(ctx.key_ptr[g + 1])
        pair_lo, pair_hi = int(ctx.pair_ptr[g]), int(ctx.pair_ptr[g + 1])
        edge_mask = torch.zeros(int(ctx.key_edge_attr.shape[0]), dtype=torch.bool)
        if int(ctx.key_edge_index.shape[1]):
            row = ctx.key_edge_index[0]
            edge_mask = (row >= key_lo) & (row < key_hi)
        edge_idx = ctx.key_edge_index[:, edge_mask] - key_lo
        tokens = _slice_tokens(ctx, g)
        out.append(DecoderContextV1(
            graph_s=ctx.graph_s[g:g + 1], key_s=ctx.key_s[key_lo:key_hi],
            key_v=ctx.key_v[key_lo:key_hi], u0=ctx.u0[key_lo:key_hi],
            key_graph=torch.zeros(key_hi - key_lo, dtype=torch.int64),
            key_ptr=torch.tensor([0, key_hi - key_lo], dtype=torch.int64),
            key_edge_index=edge_idx,
            key_edge_attr=ctx.key_edge_attr[edge_mask],
            pair_s=ctx.pair_s[pair_lo:pair_hi],
            intent_pair_index=ctx.intent_pair_index[:, pair_lo:pair_hi] - key_lo,
            pair_graph=torch.zeros(pair_hi - pair_lo, dtype=torch.int64),
            pair_ptr=torch.tensor([0, pair_hi - pair_lo], dtype=torch.int64),
            token_index=tokens[0], token_type=tokens[1],
            token_graph=tokens[2], token_ptr=tokens[3],
            q0_raw=ctx.q0_raw[g:g + 1],
            endpoint0_logit=ctx.endpoint0_logit[g:g + 1],
            schema=ctx.schema, bridge_spec_sha256=ctx.bridge_spec_sha256,
            encoder_ckpt_sha256=ctx.encoder_ckpt_sha256,
            precision_version=ctx.precision_version))
    return out


def _slice_tokens(ctx: DecoderContextV1, graph: int) -> tuple[torch.Tensor, ...]:
    lo, hi = int(ctx.token_ptr[graph]), int(ctx.token_ptr[graph + 1])
    key_base = int(ctx.key_ptr[graph])
    pair_base = int(ctx.pair_ptr[graph])
    index = ctx.token_index[lo:hi].clone()
    key_mask = index >= 0
    if int(key_mask.sum()):
        types = ctx.token_type[lo:hi].to(torch.int64)
        key_rows = key_mask & (types == 1)
        pair_rows = key_mask & (types == 2)
        index[key_rows] = index[key_rows] - key_base
        index[pair_rows] = index[pair_rows] - pair_base
    return (index, ctx.token_type[lo:hi].clone(),
            torch.zeros(hi - lo, dtype=torch.int64),
            torch.tensor([0, hi - lo], dtype=torch.int64))


def concat_contexts(contexts: list[DecoderContextV1],
                    *, bridge_spec_sha256: str | None = None) -> DecoderContextV1:
    """Concatenate single-graph (or multi-graph) contexts into one batch."""
    if not contexts:
        raise DualDecoderError("V661_CACHE_CONCAT", "no contexts to concatenate")
    first = contexts[0]
    graph_offset = key_offset = pair_offset = 0
    token_offset = 0
    graph_s, key_s, key_v, u0 = [], [], [], []
    key_graph, key_edges, key_attrs = [], [], []
    pair_s, pair_index, pair_graph = [], [], []
    token_index, token_type, token_graph = [], [], []
    key_ptr, pair_ptr = [0], [0]
    for ctx in contexts:
        n_graphs = int(ctx.n_graphs)
        n_keys = int(ctx.n_keys)
        n_pairs = int(ctx.n_pairs)
        graph_s.append(ctx.graph_s)
        key_s.append(ctx.key_s)
        key_v.append(ctx.key_v)
        u0.append(ctx.u0)
        key_graph.append(ctx.key_graph + graph_offset)
        if int(ctx.key_edge_index.shape[1]):
            key_edges.append(ctx.key_edge_index + key_offset)
            key_attrs.append(ctx.key_edge_attr)
        pair_s.append(ctx.pair_s)
        pair_index.append(ctx.intent_pair_index + key_offset)
        pair_graph.append(ctx.pair_graph + graph_offset)
        if int(ctx.token_index.numel()):
            index = ctx.token_index.clone()
            types = ctx.token_type.to(torch.int64)
            rows = index >= 0
            index[rows & (types == 1)] += key_offset
            index[rows & (types == 2)] += pair_offset
            token_index.append(index)
            token_type.append(ctx.token_type)
            token_graph.append(ctx.token_graph + graph_offset)
        for g in range(n_graphs):
            key_ptr.append(int(key_ptr[-1])
                           + int(ctx.key_ptr[g + 1]) - int(ctx.key_ptr[g]))
            pair_ptr.append(int(pair_ptr[-1])
                            + int(ctx.pair_ptr[g + 1]) - int(ctx.pair_ptr[g]))
        token_offset += int(ctx.token_index.numel())
        graph_offset += n_graphs
        key_offset += n_keys
        pair_offset += n_pairs
    token_ptr = _cumulative_token_ptr(contexts)
    key_edges_t = (torch.cat(key_edges, dim=1) if key_edges else
                   torch.zeros(2, 0, dtype=torch.int64))
    key_attrs_t = (torch.cat(key_attrs, dim=0) if key_attrs else
                   torch.zeros(0, int(first.key_edge_attr.shape[1])))
    return DecoderContextV1(
        graph_s=torch.cat(graph_s, dim=0), key_s=torch.cat(key_s, dim=0),
        key_v=torch.cat(key_v, dim=0), u0=torch.cat(u0, dim=0),
        key_graph=torch.cat(key_graph, dim=0),
        key_ptr=torch.tensor(key_ptr, dtype=torch.int64),
        key_edge_index=key_edges_t, key_edge_attr=key_attrs_t,
        pair_s=torch.cat(pair_s, dim=0),
        intent_pair_index=torch.cat(pair_index, dim=1),
        pair_graph=torch.cat(pair_graph, dim=0),
        pair_ptr=torch.tensor(pair_ptr, dtype=torch.int64),
        token_index=torch.cat(token_index, dim=0),
        token_type=torch.cat(token_type, dim=0),
        token_graph=torch.cat(token_graph, dim=0),
        token_ptr=torch.tensor(token_ptr, dtype=torch.int64),
        q0_raw=torch.cat([ctx.q0_raw for ctx in contexts], dim=0),
        endpoint0_logit=torch.cat([ctx.endpoint0_logit for ctx in contexts],
                                  dim=0),
        schema=first.schema,
        bridge_spec_sha256=str(bridge_spec_sha256 or first.bridge_spec_sha256),
        encoder_ckpt_sha256=first.encoder_ckpt_sha256,
        precision_version=first.precision_version)


def _cumulative_token_ptr(contexts: list[DecoderContextV1]) -> list[int]:
    ptr = [0]
    for ctx in contexts:
        for g in range(int(ctx.n_graphs)):
            ptr.append(ptr[-1] + int(ctx.token_ptr[g + 1])
                       - int(ctx.token_ptr[g]))
    return ptr


def cache_contexts(records: list[FrameRecord]) -> DecoderContextV1:
    """Concatenate cached records into one batched context (cache-hit path)."""
    return concat_contexts([record.context for record in records])


__all__ = [
    "CACHE_KEY_FIELDS", "CacheIdentity", "FrameRecord", "PacketCache",
    "cache_contexts", "concat_contexts", "frame_cache_key",
    "split_context_by_graph",
]
