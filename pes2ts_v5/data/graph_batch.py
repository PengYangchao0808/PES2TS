
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Mapping, Sequence

import numpy as np
import torch

from pes2ts_v5.models.dual_decoder.contracts import (
    DecoderQCInputsV1,
    DualDecoderError,
    process_graph_qc_dim,
)

EDGE_PACK_DIM: Final[int] = 17
FORWARD_KEYS: Final[tuple[str, ...]] = (
    "z", "pos", "graph_index", "key_index", "is_key", "degK", "intent_role",
    "edge_index", "edge_attr", "b_src", "b_tgt", "delta_b_intent", "abs_delta",
    "is_changed", "cv_target_delta", "signed_intent")
SUPERVISION_KEYS: Final[tuple[str, ...]] = (
    "y_teacher", "pair_index", "pair_edit", "frame_weight", "q_true",
    "q_mask", "y_endpoint", "endpoint_mask")
_QC_SLICES: Final[dict[str, tuple[int, int]]] = {
    "E": (0, 1), "Fp": (1, 2), "Fk": (2, 11), "Fe": (11, 12)}

@dataclass(frozen=True)
class FrameArrays:

    position: int
    curve_id: str
    direction: str
    label_status: str
    forward_view: Mapping[str, np.ndarray]
    supervision: Mapping[str, Any]
    qc: Mapping[str, np.ndarray] | None = None
    group_key: str = ""
    sample_id: str = ""
    stratum: str = ""
    intent_class: str = ""
    split: str = ""

    def __post_init__(self) -> None:
        missing = [k for k in FORWARD_KEYS if k not in self.forward_view]
        if missing:
            raise DualDecoderError(
                "V661_BATCH_FORWARD_KEYS",
                f"position {self.position}: forward view missing {missing}")
        missing_sup = [k for k in SUPERVISION_KEYS if k not in self.supervision]
        if missing_sup:
            raise DualDecoderError(
                "V661_BATCH_SUPERVISION",
                f"position {self.position}: supervision missing {missing_sup}")

@dataclass(frozen=True)
class GraphBatch:

    forward_view: dict[str, torch.Tensor]
    supervision: dict[str, Any]
    positions: tuple[int, ...]
    sample_ids: tuple[str, ...]
    curve_ids: tuple[str, ...]
    label_status: tuple[str, ...]
    split: str
    qc: DecoderQCInputsV1 | None = None
    frame_meta: tuple[dict[str, str], ...] = field(default_factory=tuple)

    @property
    def n_graphs(self) -> int:
        return int(self.forward_view["cv_target_delta"].shape[0])

    @property
    def n_keys(self) -> int:
        return int(self.forward_view["key_index"].numel())

    @property
    def n_pairs(self) -> int:
        return int(self.supervision["pair_index"].shape[1])

    def to(self, device: str | torch.device) -> "GraphBatch":
        forward = {k: (v.to(device) if torch.is_tensor(v) else v)
                   for k, v in self.forward_view.items()}
        supervision = {k: (v.to(device) if torch.is_tensor(v) else v)
                       for k, v in self.supervision.items()}
        qc = None if self.qc is None else DecoderQCInputsV1(
            move_qc=self.qc.move_qc.to(device),
            move_mask=self.qc.move_mask.to(device),
            process_graph_qc=self.qc.process_graph_qc.to(device),
            process_graph_mask=self.qc.process_graph_mask.to(device),
            process_pair_qc=self.qc.process_pair_qc.to(device),
            process_pair_mask=self.qc.process_pair_mask.to(device),
            qc_schema=self.qc.qc_schema, qc_groups=self.qc.qc_groups)
        return GraphBatch(forward, supervision, self.positions,
                          self.sample_ids, self.curve_ids, self.label_status,
                          self.split, qc, self.frame_meta)

def collate_frames(frames: Sequence[FrameArrays], *, split: str = ""
                   ) -> GraphBatch:
    if not frames:
        raise DualDecoderError("V661_BATCH_EMPTY", "cannot collate 0 frames")
    node_offsets: list[int] = []
    edge_offsets: list[int] = []
    n_nodes = n_edges = 0
    for frame in frames:
        node_offsets.append(n_nodes)
        edge_offsets.append(n_edges)
        n_nodes += int(np.asarray(frame.forward_view["z"]).shape[0])
        n_edges += int(np.asarray(frame.forward_view["edge_index"]).shape[1])
    forward: dict[str, list[torch.Tensor]] = {k: [] for k in FORWARD_KEYS}
    graph_index: list[torch.Tensor] = []
    key_index: list[torch.Tensor] = []
    edge_index: list[torch.Tensor] = []
    for graph, frame in enumerate(frames):
        view = frame.forward_view
        n_atoms = int(np.asarray(view["z"]).shape[0])
        for key in ("z", "pos", "is_key", "degK", "intent_role", "edge_attr",
                    "b_src", "b_tgt", "delta_b_intent", "abs_delta",
                    "is_changed"):
            forward[key].append(torch.as_tensor(view[key]))
        graph_index.append(torch.full((n_atoms,), graph, dtype=torch.int64))
        key_index.append(torch.as_tensor(view["key_index"]).long()
                          + node_offsets[graph])
        edge_index.append(torch.as_tensor(view["edge_index"]).long()
                          + node_offsets[graph])
        value = np.asarray(view["cv_target_delta"]).reshape(1, -1)
        forward["cv_target_delta"].append(torch.as_tensor(value))
        signed = np.asarray(view["signed_intent"]).reshape(-1)
        forward["signed_intent"].append(
            torch.as_tensor(signed[:1] if signed.size else np.zeros(1)))
    specialised = ("graph_index", "key_index", "edge_index")
    forward_tensors = {k: torch.cat(v, dim=0) for k, v in forward.items()
                       if k not in specialised}
    forward_tensors["graph_index"] = torch.cat(graph_index)
    forward_tensors["key_index"] = torch.cat(key_index)
    forward_tensors["edge_index"] = torch.cat(edge_index, dim=1)
    supervision: dict[str, Any] = {
        "y_teacher": torch.cat([torch.as_tensor(f.supervision["y_teacher"])
                                for f in frames], dim=0),
        "pair_index": _collate_pairs(frames, node_offsets),
        "pair_edit": torch.cat([torch.as_tensor(
            np.asarray(f.supervision["pair_edit"]).reshape(-1))
            for f in frames], dim=0),
        "frame_weight": torch.tensor(
            [float(f.supervision["frame_weight"]) for f in frames],
            dtype=torch.float32),
        "q_true": torch.tensor(
            [float(f.supervision["q_true"]) for f in frames],
            dtype=torch.float32),
        "q_mask": torch.tensor(
            [bool(f.supervision["q_mask"]) for f in frames], dtype=torch.bool),
        "y_endpoint": torch.tensor(
            [float(f.supervision["y_endpoint"]) for f in frames],
            dtype=torch.float32),
        "endpoint_mask": torch.tensor(
            [bool(f.supervision["endpoint_mask"]) for f in frames],
            dtype=torch.bool),
    }
    qc = _collate_qc(frames) if any(f.qc is not None for f in frames) else None
    return GraphBatch(
        forward_view=forward_tensors, supervision=supervision,
        positions=tuple(int(f.position) for f in frames),
        sample_ids=tuple(str(f.sample_id or f.position) for f in frames),
        curve_ids=tuple(str(f.curve_id) for f in frames),
        label_status=tuple(str(f.label_status) for f in frames),
        split=str(split or (frames[0].split if frames else "")),
        qc=qc,
        frame_meta=tuple({"stratum": f.stratum,
                          "intent_class": f.intent_class,
                          "group_key": f.group_key} for f in frames))

def _collate_pairs(frames: Sequence[FrameArrays],
                   node_offsets: Sequence[int]) -> torch.Tensor:
    pairs: list[torch.Tensor] = []
    for graph, frame in enumerate(frames):
        pair_index = np.asarray(frame.supervision["pair_index"], dtype=np.int64)
        if pair_index.size == 0:
            pairs.append(torch.zeros(2, 0, dtype=torch.int64))
            continue
        if pair_index.ndim != 2 or pair_index.shape[0] != 2:
            raise DualDecoderError(
                "V661_BATCH_PAIR_INDEX",
                "pair_index must be [2,P] in global node rows")
        pairs.append(torch.as_tensor(pair_index) + int(node_offsets[graph]))
    return torch.cat(pairs, dim=1)

def _collate_qc(frames: Sequence[FrameArrays]) -> DecoderQCInputsV1 | None:
    move_qc, move_mask, graph_qc, graph_mask, pair_qc, pair_mask = (
        [], [], [], [], [], [])
    groups: tuple[str, ...] = ()
    schema = "eg11"
    for frame in frames:
        if frame.qc is None:
            continue
        qc = frame.qc
        move_qc.append(torch.as_tensor(qc["move_qc"], dtype=torch.float32))
        move_mask.append(torch.as_tensor(qc["move_mask"]).bool())
        schema = str(qc.get("qc_schema", schema))
        width = process_graph_qc_dim(schema) or 1   # eg11_es -> 2 ([E_start_ref, align_F_dR])
        graph_qc.append(torch.as_tensor(qc["process_graph_qc"],
                                        dtype=torch.float32).reshape(-1, width))
        graph_mask.append(torch.as_tensor(qc["process_graph_mask"]).bool()
                          .reshape(-1, width))
        pair_qc.append(torch.as_tensor(qc["process_pair_qc"],
                                       dtype=torch.float32).reshape(-1, 1))
        pair_mask.append(torch.as_tensor(qc["process_pair_mask"]).bool()
                         .reshape(-1, 1))
        groups = tuple(qc.get("qc_groups", groups))
    if not move_qc:
        return None
    return DecoderQCInputsV1(
        move_qc=torch.cat(move_qc, dim=0), move_mask=torch.cat(move_mask, dim=0),
        process_graph_qc=torch.cat(graph_qc, dim=0),
        process_graph_mask=torch.cat(graph_mask, dim=0),
        process_pair_qc=torch.cat(pair_qc, dim=0),
        process_pair_mask=torch.cat(pair_mask, dim=0),
        qc_schema=schema, qc_groups=groups)
