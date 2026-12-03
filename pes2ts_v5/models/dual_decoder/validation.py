"""Exact shape/prefix-sum validation of packets and decoder contexts.

Split out of :mod:`pes2ts_v5.models.dual_decoder.contracts` (350-line gate);
public names are re-exported from ``contracts``.
"""

from __future__ import annotations

import torch

from pes2ts_v5.models.dual_decoder.records import (
    DECODER_CONTEXT_TENSOR_FIELDS,
    EDGE_MSG_DIM,
    HIDDEN_DIM,
    KEY_EDGE_ATTR_DIM,
    KEY_V_CHANNELS,
    KEY_V_DIM,
    PAIR_S_DIM,
    Z_DIM,
    CoarsePacket,
    DecoderContextV1,
    DualDecoderError,
)


def validate_coarse_packet(packet: CoarsePacket, *, n_graphs: int, n_nodes: int,
                           n_keys: int, n_edges: int) -> None:
    """Exact shape check of the six packet fields (typed)."""
    if not isinstance(packet, CoarsePacket):
        raise DualDecoderError(
            "V661_PACKET_TYPE",
            f"encoder must return CoarsePacket, got {type(packet).__name__}")
    expected = {
        "z": (int(n_graphs), Z_DIM),
        "edge_msg": (int(n_edges), EDGE_MSG_DIM),
        "node_h": (int(n_nodes), HIDDEN_DIM),
        "u0": (int(n_keys), 3),
        "q0_raw": (int(n_graphs),),
        "e0": (int(n_graphs),),
    }
    for name, want in expected.items():
        tensor = getattr(packet, name)
        if not isinstance(tensor, torch.Tensor):
            raise DualDecoderError(
                "V661_PACKET_FIELD",
                f"CoarsePacket.{name} must be a Tensor")
        if tuple(tensor.shape) != want:
            raise DualDecoderError(
                "V661_PACKET_SHAPE",
                f"CoarsePacket.{name} must be {list(want)}, got "
                f"{list(tensor.shape)}")
        if tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
            raise DualDecoderError(
                "V661_PACKET_VALUE",
                f"CoarsePacket.{name} must be finite fp32, got {tensor.dtype}")


def validate_decoder_context(ctx: DecoderContextV1) -> None:
    """Prefix-sum + shape audit of a :class:`DecoderContextV1` (frozen §5.2)."""
    if not isinstance(ctx, DecoderContextV1):
        raise DualDecoderError(
            "V661_CONTEXT_TYPE",
            f"expected DecoderContextV1, got {type(ctx).__name__}")
    n_graphs = int(ctx.graph_s.shape[0])
    n_keys = int(ctx.key_s.shape[0])
    n_pairs = int(ctx.pair_s.shape[0])
    n_edges = int(ctx.key_edge_attr.shape[0])
    n_tokens = int(ctx.token_index.shape[0])
    expected = {
        "graph_s": (n_graphs, Z_DIM), "key_s": (n_keys, HIDDEN_DIM),
        "key_v": (n_keys, KEY_V_CHANNELS, KEY_V_DIM), "u0": (n_keys, 3),
        "key_graph": (n_keys,), "key_ptr": (n_graphs + 1,),
        "key_edge_index": (2, n_edges),
        "key_edge_attr": (n_edges, KEY_EDGE_ATTR_DIM),
        "pair_s": (n_pairs, PAIR_S_DIM),
        "intent_pair_index": (2, n_pairs), "pair_graph": (n_pairs,),
        "pair_ptr": (n_graphs + 1,), "token_index": (n_tokens,),
        "token_type": (n_tokens,), "token_graph": (n_tokens,),
        "token_ptr": (n_graphs + 1,), "q0_raw": (n_graphs,),
        "endpoint0_logit": (n_graphs,),
    }
    for name, want in expected.items():
        got = tuple(getattr(ctx, name).shape)
        if got != want:
            raise DualDecoderError(
                "V661_CONTEXT_SHAPE",
                f"{name} must be {list(want)}, got {list(got)}")
    for name, total in (("key_ptr", n_keys), ("pair_ptr", n_pairs),
                        ("token_ptr", n_tokens)):
        ptr = getattr(ctx, name)
        if int(ptr[0]) != 0 or int(ptr[-1]) != int(total) or bool(
                (ptr[1:] < ptr[:-1]).any()):
            raise DualDecoderError(
                "V661_CONTEXT_PTR",
                f"{name} must be a monotone prefix sum 0..{total}, got "
                f"{ptr.tolist()}")
    if n_tokens != n_graphs + n_keys + n_pairs:
        raise DualDecoderError(
            "V661_CONTEXT_TOKEN_LAYOUT",
            f"T={n_tokens} must equal G+K+P={n_graphs + n_keys + n_pairs}")
    for name in DECODER_CONTEXT_TENSOR_FIELDS:
        tensor = getattr(ctx, name)
        if tensor.is_floating_point() and not bool(
                torch.isfinite(tensor).all()):
            raise DualDecoderError(
                "V661_CONTEXT_NONFINITE", f"{name} contains non-finite values")
