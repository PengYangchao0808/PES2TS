"""Parameter-free ``LatentBridge``: ``CoarsePacket`` → ``DecoderContextV1``.

The frozen spec document lives in
:mod:`pes2ts_v5.models.dual_decoder.bridge_spec`; the geometry math lives in
:mod:`pes2ts_v5.models.dual_decoder.bridge_geometry`.  This module owns the
input boundary, the build order and the public re-exports.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from pes2ts_v5.models.dual_decoder.bridge_geometry import (
    _checked_view,
    _key_v,
    _pair_s,
    _reconstruct,
)
from pes2ts_v5.models.dual_decoder.bridge_key_graph import _key_edges
from pes2ts_v5.models.dual_decoder.bridge_spec import (
    BRIDGE_SPEC_SCHEMA,
    BRIDGE_SPEC_SHA256,
    BRIDGE_VERSION,
    FORBIDDEN_CONTEXT_ALL_NAMES,
    KEY_EDGE_TYPE_COVALENT,
    KEY_EDGE_TYPE_SPATIAL,
    KEY_GRAPH_CUTOFF_ANGSTROM,
    KEY_GRAPH_MAX_NEIGHBORS,
    KEY_V_CHANNEL_NAMES,
    PAIR_S_LAYOUT,
    REQUIRED_FORWARD_KEYS,
    bridge_spec_sha256,
    canonical_sha256,
    fixed_sketch_matrix,
)
from pes2ts_v5.models.dual_decoder.records import (
    Z_DIM,
    CoarsePacket,
    DecoderContextV1,
    DualDecoderError,
)
from pes2ts_v5.models.dual_decoder.tokens import build_token_layout


class LatentBridge(nn.Module):
    """Parameter-free ``(CoarsePacket, forward_view) -> DecoderContextV1``."""

    def __init__(self, *, encoder_ckpt_sha256: str = "") -> None:
        super().__init__()
        self.register_buffer("w_fixed", fixed_sketch_matrix(), persistent=False)
        if int(sum(p.numel() for p in self.parameters())):
            raise DualDecoderError(
                "V661_BRIDGE_PARAMS", "LatentBridge must be parameter free")
        self.encoder_ckpt_sha256 = str(encoder_ckpt_sha256)

    def build_context(self, packet: CoarsePacket,
                      forward_view: Mapping[str, Any]) -> DecoderContextV1:
        view = _checked_view(forward_view)
        if not isinstance(packet, CoarsePacket):
            raise DualDecoderError(
                "V661_BRIDGE_PACKET", "build_context needs a CoarsePacket")
        pairs = _reconstruct(view)
        n_graphs = int(view["cv_target_delta"].shape[0])
        n_keys = int(pairs["key_index"].numel())
        n_pairs = int(pairs["n_pairs"])
        if tuple(packet.z.shape) != (n_graphs, Z_DIM):
            raise DualDecoderError(
                "V661_BRIDGE_PACKET",
                f"packet.z {list(packet.z.shape)} != [{n_graphs},{Z_DIM}]")
        if int(packet.node_h.shape[0]) != int(view["pos"].shape[0]):
            raise DualDecoderError(
                "V661_BRIDGE_PACKET", "packet.node_h rows != pos rows")
        if int(packet.u0.shape[0]) != n_keys:
            raise DualDecoderError(
                "V661_BRIDGE_PACKET",
                f"packet.u0 {list(packet.u0.shape)} != K={n_keys}")
        key_s = packet.node_h[pairs["key_index"]]
        u0 = packet.u0[pairs["key_permutation"]]
        key_v = _key_v(view, u0, pairs, n_graphs)
        pair_s = _pair_s(view, key_s, pairs, self.w_fixed)
        key_edge_index, key_edge_attr = _key_edges(view, pairs, n_keys)
        (token_index, token_type, token_graph, token_ptr,
         key_ptr, pair_ptr) = build_token_layout(
            pairs["key_graph"], pairs["pair_graph"], n_graphs, n_keys, n_pairs)
        return DecoderContextV1(
            graph_s=packet.z, key_s=key_s, key_v=key_v, u0=u0,
            key_graph=pairs["key_graph"], key_ptr=key_ptr,
            key_edge_index=key_edge_index, key_edge_attr=key_edge_attr,
            pair_s=pair_s, intent_pair_index=pairs["pair_key_slots"],
            pair_graph=pairs["pair_graph"], pair_ptr=pair_ptr,
            token_index=token_index, token_type=token_type,
            token_graph=token_graph, token_ptr=token_ptr,
            q0_raw=packet.q0_raw, endpoint0_logit=packet.e0,
            bridge_spec_sha256=BRIDGE_SPEC_SHA256,
            encoder_ckpt_sha256=self.encoder_ckpt_sha256)


def detach_reference_sha(state: Mapping[str, torch.Tensor]) -> str:
    """Small helper for cache identities (sorted-key SHA over tensors)."""
    import hashlib

    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode("utf-8"))
        h.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


__all__ = [
    "BRIDGE_SPEC_SHA256", "BRIDGE_SPEC_SCHEMA", "BRIDGE_VERSION",
    "FORBIDDEN_CONTEXT_ALL_NAMES", "KEY_EDGE_TYPE_COVALENT",
    "KEY_EDGE_TYPE_SPATIAL", "KEY_GRAPH_CUTOFF_ANGSTROM",
    "KEY_GRAPH_MAX_NEIGHBORS", "KEY_V_CHANNEL_NAMES", "LatentBridge",
    "PAIR_S_LAYOUT", "REQUIRED_FORWARD_KEYS", "bridge_spec_sha256",
    "canonical_sha256", "fixed_sketch_matrix",
]
