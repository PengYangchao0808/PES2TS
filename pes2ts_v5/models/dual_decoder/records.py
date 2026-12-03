"""V6.1 dual-decoder contracts — contexts, packets and the QC input view.

Ported (data contracts only, no training loop) from the frozen V5.4.3
implementation at ``frozen/v4-v54-history`` @ ``8e956463``:
``pes2ts_core/pesn/models/v543/contracts.py``.  Frozen numeric constants are
reproduced verbatim so the A0 encoder / bridge / decoders can reproduce the
historical forward; nothing here imports the frozen tree (arch_guard G3).

The V6.1 extension is :class:`DecoderQCInputsV1`: two mutually isolated track
views of the offline QC sidecar (eg11 matrix only):

* MOVE ``move_qc[K,12]`` columns ``E, Fp, Fk[9], Fe`` (design §4, fixed order);
* PROCESS ``process_graph_qc[G,1]`` = E and ``process_pair_qc[M,1]`` = Fp.

Masks are boolean and per-channel; a disabled/absent group is zeroed by
``where`` before it reaches a decoder (design §4), while a genuine physical
zero keeps its mask entry true.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

# -- encoder / bridge geometry (frozen V5.4.3 values) ------------------------
HIDDEN_DIM: Final[int] = 48
Z_DIM: Final[int] = 64
EDGE_MSG_DIM: Final[int] = 48
ELEM_DIM: Final[int] = 16
NODE_FEATURE_DIM: Final[int] = 5
CV_MAX: Final[int] = 4
GRAPH_COND_DIM: Final[int] = CV_MAX + 1
EDGE_INPUT_DIM: Final[int] = 22
A_REF: Final[float] = 0.08
KEY_V_CHANNELS: Final[int] = 8
KEY_V_DIM: Final[int] = 3
PAIR_S_DIM: Final[int] = 48
KEY_EDGE_ATTR_DIM: Final[int] = 8
DECODER_CONTEXT_SCHEMA: Final[str] = "decoder_context_v1"
PRECISION_VERSION: Final[str] = "fp32_v1"

#: 18 tensor fields of :class:`DecoderContextV1`, in frozen §5.2 order.
DECODER_CONTEXT_TENSOR_FIELDS: Final[tuple[str, ...]] = (
    "graph_s", "key_s", "key_v", "u0",
    "key_graph", "key_ptr", "key_edge_index", "key_edge_attr",
    "pair_s", "intent_pair_index", "pair_graph", "pair_ptr",
    "token_index", "token_type", "token_graph", "token_ptr",
    "q0_raw", "endpoint0_logit",
)
DECODER_CONTEXT_IDENTITY_FIELDS: Final[tuple[str, ...]] = (
    "schema", "bridge_spec_sha256", "encoder_ckpt_sha256", "precision_version")

MOVE_CONTEXT_FIELDS: Final[tuple[str, ...]] = (
    "graph_s", "key_s", "key_v", "u0",
    "key_edge_index", "key_edge_attr", "key_graph", "key_ptr")
PROCESS_CONTEXT_FIELDS: Final[tuple[str, ...]] = (
    "graph_s", "key_s", "pair_s", "intent_pair_index",
    "key_graph", "pair_graph", "key_ptr", "pair_ptr",
    "token_index", "token_type", "token_graph", "token_ptr",
    "q0_raw", "endpoint0_logit")
MOVE_FORBIDDEN_FIELDS: Final[tuple[str, ...]] = tuple(
    f for f in DECODER_CONTEXT_TENSOR_FIELDS if f not in MOVE_CONTEXT_FIELDS)
PROCESS_FORBIDDEN_FIELDS: Final[tuple[str, ...]] = tuple(
    f for f in DECODER_CONTEXT_TENSOR_FIELDS if f not in PROCESS_CONTEXT_FIELDS)

#: The frozen supervision-key tuple (never a model input).
SUPERVISION_KEYS: Final[tuple[str, ...]] = (
    "y_teacher", "pair_index", "pair_edit", "frame_weight", "frame_mask",
    "d0", "sample_ids", "curve_ids", "intent_ids")

# -- QC view (eg11 only) -----------------------------------------------------
#: MOVE QC column order: E, Fp, Fk[9], Fe (design §4; never reordered).
MOVE_QC_GROUPS: Final[dict[str, tuple[int, int]]] = {
    "E": (0, 1), "Fp": (1, 2), "Fk": (2, 11), "Fe": (11, 12)}
MOVE_QC_DIM: Final[int] = 12
PROCESS_GRAPH_QC_DIM: Final[int] = 1
PROCESS_PAIR_QC_DIM: Final[int] = 1
#: QC schemas: ``eg11`` (x0-referenced E, historical) and ``eg11_es`` (V6.1 arm B:
#: E referenced to the walk's first frame + graph-level ``ALIGN`` column).  The two
#: energy references must never co-exist in one model input (second-order leak).
QC_SCHEMAS: Final[tuple[str, ...]] = ("eg11", "eg11_es")
#: Groups valid for the historical ``eg11`` schema (unchanged for parity).
QC_GROUPS: Final[tuple[str, ...]] = ("E", "Fp", "Fk", "Fe")
#: Every group any schema may declare (ALIGN is eg11_es only, graph QC column 1).
QC_GROUPS_ALL: Final[tuple[str, ...]] = ("E", "Fp", "Fk", "Fe", "ALIGN")
QC_GROUPS_BY_SCHEMA: Final[dict[str, tuple[str, ...]]] = {
    "eg11": QC_GROUPS, "eg11_es": QC_GROUPS_ALL}


def qc_groups_for_schema(qc_schema: str) -> tuple[str, ...]:
    return QC_GROUPS_BY_SCHEMA.get(str(qc_schema), QC_GROUPS)
#: graph QC width per schema: eg11 -> [E]; eg11_es -> [E_start_ref, align_F_dR].
PROCESS_GRAPH_QC_DIM_BY_SCHEMA: Final[dict[str, int]] = {"eg11": 1, "eg11_es": 2}
PROCESS_GRAPH_QC_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "eg11": ("E",), "eg11_es": ("E", "ALIGN")}
QC_ENERGY_REFERENCE_BY_SCHEMA: Final[dict[str, str]] = {
    "eg11": "x0", "eg11_es": "start"}


def process_graph_qc_dim(qc_schema: str) -> int:
    """Graph QC width for ``qc_schema`` (0 for ``none``/unknown)."""
    return int(PROCESS_GRAPH_QC_DIM_BY_SCHEMA.get(str(qc_schema), 0))


#: Frozen decoder parameter counts (history) and the eg11 widened counts.
HISTORICAL_M1_PARAMS: Final[int] = 37_272
HISTORICAL_P3_PARAMS: Final[int] = 36_210
M1_PARAMS_EG11: Final[int] = 38_904
P3_PARAMS_EG11: Final[int] = 36_322
#: eg11_es widens ``graph_proj`` by one graph QC column (ALIGN): +P3_HIDDEN weights.
P3_PARAMS_EG11_ES: Final[int] = P3_PARAMS_EG11 + 56


class DualDecoderError(RuntimeError):
    """Typed refusal of the dual-decoder model layer (``code``/``detail``)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)
        self.detail = str(detail)


class TrackIsolationError(DualDecoderError, AttributeError):
    """A track view was asked for the other track's field."""


@dataclass(frozen=True, slots=True)
class CoarsePacket:
    """Frozen encoder output: six fields, nothing else."""

    z: torch.Tensor             # [G, 64]
    edge_msg: torch.Tensor      # [E, 48]
    node_h: torch.Tensor        # [N, 48]
    u0: torch.Tensor            # [K, 3] (graph-contiguous key order)
    q0_raw: torch.Tensor        # [G]
    e0: torch.Tensor            # [G] raw endpoint logit

    @property
    def n_graphs(self) -> int:
        return int(self.z.shape[0])

    @property
    def q0(self) -> torch.Tensor:
        return torch.tanh(self.q0_raw)


@dataclass(frozen=True, slots=True)
class DecoderContextV1:
    """Frozen, parameter-free decoder context (V5.4.3 §5.2 field table)."""

    graph_s: torch.Tensor
    key_s: torch.Tensor
    key_v: torch.Tensor
    u0: torch.Tensor
    key_graph: torch.Tensor
    key_ptr: torch.Tensor
    key_edge_index: torch.Tensor
    key_edge_attr: torch.Tensor
    pair_s: torch.Tensor
    intent_pair_index: torch.Tensor
    pair_graph: torch.Tensor
    pair_ptr: torch.Tensor
    token_index: torch.Tensor
    token_type: torch.Tensor
    token_graph: torch.Tensor
    token_ptr: torch.Tensor
    q0_raw: torch.Tensor
    endpoint0_logit: torch.Tensor
    schema: str = DECODER_CONTEXT_SCHEMA
    bridge_spec_sha256: str = ""
    encoder_ckpt_sha256: str = ""
    precision_version: str = PRECISION_VERSION

    @property
    def n_graphs(self) -> int:
        return int(self.key_ptr.shape[0]) - 1

    @property
    def n_keys(self) -> int:
        return int(self.key_s.shape[0])

    @property
    def n_pairs(self) -> int:
        return int(self.pair_s.shape[0])

    def move_view(self) -> "MoveContextV1":
        return MoveContextV1.from_context(self)

    def process_view(self) -> "ProcessContextV1":
        return ProcessContextV1.from_context(self)

    def as_dict(self) -> dict[str, object]:
        return {name: getattr(self, name)
                for name in DECODER_CONTEXT_TENSOR_FIELDS}


@dataclass(frozen=True, slots=True)
class MoveContextV1:
    """Read-only MOVE view (frozen §5.2.1; no PROCESS state reachable)."""

    graph_s: torch.Tensor
    key_s: torch.Tensor
    key_v: torch.Tensor
    u0: torch.Tensor
    key_edge_index: torch.Tensor
    key_edge_attr: torch.Tensor
    key_graph: torch.Tensor
    key_ptr: torch.Tensor

    @classmethod
    def from_context(cls, ctx: DecoderContextV1) -> "MoveContextV1":
        return cls(**{name: getattr(ctx, name) for name in MOVE_CONTEXT_FIELDS})

    def __getattr__(self, name: str) -> object:
        if name in MOVE_FORBIDDEN_FIELDS:
            raise TrackIsolationError(
                "V661_TRACK_ISOLATION",
                f"MOVE view has no field {name!r}: the two track views are "
                "mutually exclusive")
        raise TrackIsolationError(
            "V661_TRACK_UNKNOWN_FIELD", f"MOVE view has no field {name!r}")


@dataclass(frozen=True, slots=True)
class ProcessContextV1:
    """Read-only PROCESS view (frozen §5.2.1; no MOVE state reachable)."""

    graph_s: torch.Tensor
    key_s: torch.Tensor
    pair_s: torch.Tensor
    intent_pair_index: torch.Tensor
    key_graph: torch.Tensor
    pair_graph: torch.Tensor
    key_ptr: torch.Tensor
    pair_ptr: torch.Tensor
    token_index: torch.Tensor
    token_type: torch.Tensor
    token_graph: torch.Tensor
    token_ptr: torch.Tensor
    q0_raw: torch.Tensor
    endpoint0_logit: torch.Tensor

    @classmethod
    def from_context(cls, ctx: DecoderContextV1) -> "ProcessContextV1":
        return cls(**{name: getattr(ctx, name)
                      for name in PROCESS_CONTEXT_FIELDS})

    def __getattr__(self, name: str) -> object:
        if name in PROCESS_FORBIDDEN_FIELDS:
            raise TrackIsolationError(
                "V661_TRACK_ISOLATION",
                f"PROCESS view has no field {name!r}: the two track views are "
                "mutually exclusive")
        raise TrackIsolationError(
            "V661_TRACK_UNKNOWN_FIELD", f"PROCESS view has no field {name!r}")


@dataclass(frozen=True, slots=True)
class ProcessResidual:
    """PROCESS residual: pre-tanh progress delta and endpoint-logit delta."""

    delta_q_raw: torch.Tensor
    delta_e: torch.Tensor
