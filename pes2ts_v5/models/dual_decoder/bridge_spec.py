"""Frozen Bridge specification document + its canonical digest.

Split out of :mod:`pes2ts_v5.models.dual_decoder.latent_bridge` (350-line gate)
and re-exported there.  The digest is part of the context identity, so the
document is reproduced verbatim from the frozen V5.4.3 implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Final

from pes2ts_v5.models.dual_decoder.records import (
    A_REF,
    DECODER_CONTEXT_SCHEMA,
    DECODER_CONTEXT_TENSOR_FIELDS,
    HIDDEN_DIM,
    PAIR_S_DIM,
    PRECISION_VERSION,
    SUPERVISION_KEYS,
)

BRIDGE_SPEC_SCHEMA: Final[str] = "pesn_v543_latent_bridge_spec_v1"
BRIDGE_VERSION: Final[str] = "pesn_v543_latent_bridge_v1"
FORBIDDEN_CONTEXT_NAMES: Final[tuple[str, ...]] = (
    "pos", "xyz", "pair_edit", "y_teacher", "q_true", "pair_index", "d0",
    "frame_weight", "frame_mask", "reference_xyz", "future_xyz", "ts_xyz",
    "irc_history", "energy", "gradient", "split_family", "branch_id",
    "curve_id", "sample_id", "intent_id", "frame_index")
FORBIDDEN_CONTEXT_ALL_NAMES: Final[tuple[str, ...]] = tuple(
    dict.fromkeys((*SUPERVISION_KEYS, *FORBIDDEN_CONTEXT_NAMES)))
KEY_V_CHANNEL_NAMES: Final[tuple[str, ...]] = (
    "u0_over_a_ref", "breaking", "forming", "unchanged_covalent",
    "spatial_kappa", "critical_pair", "distance_weighted", "key_centroid")
UNIT_DENOM_EPS: Final[float] = 0.1
KEY_V_SPATIAL_MU: Final[float] = 3.0
KEY_V_SPATIAL_SIGMA: Final[float] = 1.0
KEY_V_DISTANCE_NORM: Final[float] = 4.0
PAIR_S_LAYOUT: Final[dict[str, tuple[int, int]]] = {
    "bond_orders": (0, 6), "flags": (6, 8), "rbf12": (8, 20),
    "geometry": (20, 24), "role_i": (24, 28), "role_j": (28, 32),
    "graph": (32, 40), "sketch": (40, 48)}
PAIR_RBF_CENTERS: Final[tuple[float, ...]] = tuple(
    float(c) for c in __import__("torch").linspace(0.0, 4.5, 12).tolist())
PAIR_RBF_SIGMA: Final[float] = 0.3
PAIR_CV_BROADCAST_SLOTS: Final[int] = 6
PAIR_SKETCH_ROWS: Final[int] = 8
KEY_GRAPH_MAX_NEIGHBORS: Final[int] = 4
KEY_GRAPH_CUTOFF_ANGSTROM: Final[float] = 6.0
KEY_EDGE_TYPE_COVALENT: Final[int] = 0
KEY_EDGE_TYPE_SPATIAL: Final[int] = 1
KEY_GRAPH_RBF_CENTERS: Final[tuple[float, ...]] = (2.0, 3.0, 4.0, 5.0)
EDGE_PACK_IS_SPATIAL: Final[int] = 12
EDGE_PACK_COVALENT_UNION: Final[int] = 13
EDGE_PACK_AROMATIC_UNION: Final[int] = 14
REQUIRED_FORWARD_KEYS: Final[tuple[str, ...]] = (
    "z", "pos", "graph_index", "key_index", "intent_role", "edge_index",
    "edge_attr", "b_src", "b_tgt", "delta_b_intent", "abs_delta",
    "is_changed", "cv_target_delta", "signed_intent")
FORWARD_VIEW_KEYS: Final[tuple[str, ...]] = (
    *REQUIRED_FORWARD_KEYS, "is_key", "degK", "endpoint_names")


def canonical_sha256(obj: Any) -> str:
    """Frozen canonical JSON digest (sorted keys, compact, UTF-8)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _sketch_sign(row: int, col: int) -> int:
    hashed = ((int(row) * HIDDEN_DIM + int(col)) * 2654435761) & 0xFFFFFFFF
    return 1 if ((hashed >> 13) & 1) == 0 else -1


def fixed_sketch_matrix(rows: int = PAIR_SKETCH_ROWS,
                        cols: int = HIDDEN_DIM) -> Any:
    import torch

    scale = 1.0 / math.sqrt(float(cols))
    values = [[scale if _sketch_sign(r, c) > 0 else -scale
               for c in range(cols)] for r in range(rows)]
    return torch.tensor(values, dtype=torch.float32)


def _bridge_spec() -> dict[str, Any]:
    """The frozen Bridge specification document (frozen by digest)."""
    context_fields = (*DECODER_CONTEXT_TENSOR_FIELDS, "schema",
                      "bridge_spec_sha256", "encoder_ckpt_sha256",
                      "precision_version")
    return {
        "schema": BRIDGE_SPEC_SCHEMA, "version": BRIDGE_VERSION,
        "context_schema": DECODER_CONTEXT_SCHEMA,
        "precision_version": PRECISION_VERSION,
        "context_fields": list(context_fields),
        "track_fields": {
            "move": ["graph_s", "key_s", "key_v", "u0", "key_edge_index",
                     "key_edge_attr", "key_graph", "key_ptr"],
            "process": ["graph_s", "key_s", "pair_s", "intent_pair_index",
                        "key_graph", "pair_graph", "key_ptr", "pair_ptr",
                        "token_index", "token_type", "token_graph",
                        "token_ptr", "q0_raw", "endpoint0_logit"],
        },
        "forbidden_names": list(FORBIDDEN_CONTEXT_ALL_NAMES),
        "a_ref": float(A_REF), "unit_denom_eps": UNIT_DENOM_EPS,
        "zero_denominator_policy": "channel_is_zero_vector",
        "key_v": {"channels": list(KEY_V_CHANNEL_NAMES),
                  "spatial_kappa": {"mu": KEY_V_SPATIAL_MU,
                                    "sigma": KEY_V_SPATIAL_SIGMA},
                  "distance_norm": KEY_V_DISTANCE_NORM},
        "pair_s": {"dim": int(PAIR_S_DIM),
                   "layout": {n: list(b) for n, b in PAIR_S_LAYOUT.items()},
                   "rbf_centers": [float(c) for c in PAIR_RBF_CENTERS],
                   "rbf_sigma": float(PAIR_RBF_SIGMA), "n_rbf": 12,
                   "cv_broadcast_slots": PAIR_CV_BROADCAST_SLOTS,
                   "sketch_rows": PAIR_SKETCH_ROWS,
                   "sketch_cols": int(HIDDEN_DIM),
                   "sketch_scale": 1.0 / math.sqrt(float(HIDDEN_DIM)),
                   "sketch_signs": [[_sketch_sign(r, c)
                                     for c in range(HIDDEN_DIM)]
                                    for r in range(PAIR_SKETCH_ROWS)]},
        "key_graph": {"max_neighbors": KEY_GRAPH_MAX_NEIGHBORS,
                      "cutoff_angstrom": KEY_GRAPH_CUTOFF_ANGSTROM,
                      "changed_pairs_bidirectional": True,
                      "undirected": True,
                      "edge_attr": ["distance", "rbf_2", "rbf_3", "rbf_4",
                                    "rbf_5", "abs_delta_b", "is_changed",
                                    "edge_type"],
                      "edge_type_values": {
                          "covalent_or_changed": KEY_EDGE_TYPE_COVALENT,
                          "spatial": KEY_EDGE_TYPE_SPATIAL},
                      "ek_bound": "2*(P + 4*K)"},
        "pair_direction": "canonical_key_slot_ascending",
        "token_layout": ["graph", "keys", "pairs"],
        "key_order": "graph_contiguous_canonical",
        "cache_key_fields": ["encoder_ckpt_sha256", "bridge_spec_sha256",
                             "input_feature_sha256", "source_frame_identity",
                             "precision_version", "code_fingerprint"],
    }


BRIDGE_SPEC_SHA256: Final[str] = canonical_sha256(_bridge_spec())


def bridge_spec_sha256() -> str:
    """Frozen Bridge-spec digest (context identity field)."""
    return BRIDGE_SPEC_SHA256
