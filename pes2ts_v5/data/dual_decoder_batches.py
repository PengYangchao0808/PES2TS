"""Training-source adapters for the dual-decoder track.

Graph-batch assembly lives in :mod:`pes2ts_v5.data.graph_batch`; this module
owns the synthetic smoke source and the injected paired-cohort source, and
re-exports the batch contract so imports stay stable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pes2ts_v5.data.curve_strata import (
    BATCH_CURVES,
    FRAMES_PER_CURVE,
    StrataIndex,
    curve_batch_positions,
    update_rng,
)
from pes2ts_v5.data.graph_batch import (
    _QC_SLICES,
    EDGE_PACK_DIM,
    FORWARD_KEYS,
    SUPERVISION_KEYS,
    FrameArrays,
    GraphBatch,
    collate_frames,
)


class DualDecoderSource:
    """The trainer's dual-decoder data boundary (deterministic in ``update``)."""

    n_train: int = 0
    n_inner_val: int = 0

    def draw_train_batch(self, update: int) -> GraphBatch:  # pragma: no cover
        raise NotImplementedError

    def inner_val_batches(self, limit: int) -> list[GraphBatch]:
        raise NotImplementedError

    def identity(self) -> dict[str, str]:  # pragma: no cover
        raise NotImplementedError


class SyntheticDualDecoderSource(DualDecoderSource):
    """Deterministic synthetic graphs — the documented smoke/CI fallback."""

    def __init__(self, *, seed: int = 17, batch_graphs: int = 4,
                 inner_val_graphs: int = 4, qc_groups: tuple[str, ...] = (),
                 with_qc: bool = True) -> None:
        self.seed = int(seed)
        self.batch_graphs = int(batch_graphs)
        self.inner_val_graphs = int(inner_val_graphs)
        self.qc_groups = tuple(qc_groups)
        self.with_qc = bool(with_qc)
        self.n_train = 1_000_000
        self.n_inner_val = int(inner_val_graphs)

    def _frame(self, rng: np.random.Generator, position: int) -> FrameArrays:
        n_atoms = int(rng.integers(5, 9))
        n_keys = int(min(n_atoms, rng.integers(2, 4)))
        z = rng.integers(1, 10, size=n_atoms).astype(np.int64)
        pos = rng.normal(size=(n_atoms, 3)).astype(np.float32) * 1.5
        key_index = np.sort(rng.choice(n_atoms, size=n_keys,
                                       replace=False)).astype(np.int64)
        is_key = np.zeros(n_atoms, dtype=np.float32)
        is_key[key_index] = 1.0
        degK = rng.integers(1, 4, size=n_atoms).astype(np.float32)
        role = np.zeros((n_atoms, 3), dtype=np.float32)
        role[:, 2] = 1.0
        role[key_index, 0] = (rng.random(n_keys) < 0.5).astype(np.float32)
        role[key_index, 1] = 1.0 - role[key_index, 0]
        changed = set()
        for k in range(n_keys):
            if k + 1 < n_keys:
                changed.add((int(key_index[k]), int(key_index[k + 1])))
        src: list[int] = []
        dst: list[int] = []
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if rng.random() < 0.5 or (i, j) in changed:
                    src.extend((i, j))
                    dst.extend((j, i))
        edge_index = np.asarray([src, dst], dtype=np.int64)
        n_edges = int(edge_index.shape[1])
        edge_attr = np.zeros((n_edges, EDGE_PACK_DIM), dtype=np.float32)
        edge_attr[:, 13] = 1.0
        edge_attr[:, 12] = (np.arange(n_edges) % 2).astype(np.float32)
        b_src = np.zeros(n_edges, dtype=np.float32)
        b_tgt = np.zeros(n_edges, dtype=np.float32)
        delta_b = np.zeros(n_edges, dtype=np.float32)
        abs_delta = np.zeros(n_edges, dtype=np.float32)
        is_changed = np.zeros(n_edges, dtype=np.float32)
        for e in range(n_edges):
            a, b = int(edge_index[0, e]), int(edge_index[1, e])
            if (min(a, b), max(a, b)) in changed:
                delta_b[e] = 0.5
                abs_delta[e] = 0.5
                is_changed[e] = 1.0
                b_src[e], b_tgt[e] = 1.0, 1.5
        cv = np.zeros((1, 4), dtype=np.float32)
        cv[0, 0] = 0.2
        forward = {
            "z": z, "pos": pos,
            "graph_index": np.zeros(n_atoms, dtype=np.int64),
            "key_index": key_index, "is_key": is_key, "degK": degK,
            "intent_role": role, "edge_index": edge_index,
            "edge_attr": edge_attr, "b_src": b_src, "b_tgt": b_tgt,
            "delta_b_intent": delta_b, "abs_delta": abs_delta,
            "is_changed": is_changed, "cv_target_delta": cv,
            "signed_intent": np.asarray([1.0], dtype=np.float32)}
        n_pair_edges = int(sum(1 for a, b in changed))
        pair_index = np.zeros((2, n_pair_edges), dtype=np.int64)
        pair_edit = np.zeros(n_pair_edges, dtype=np.float32)
        for col, (a, b) in enumerate(sorted(changed)):
            pair_index[:, col] = (a, b)
            pair_edit[col] = 0.5
        supervision = {
            "y_teacher": rng.normal(size=(n_keys, 3)).astype(np.float32) * 0.1,
            "pair_index": pair_index, "pair_edit": pair_edit,
            "frame_weight": 1.0, "q_true": float(rng.uniform(-1, 1)),
            "q_mask": True, "y_endpoint": float(rng.integers(0, 2)),
            "endpoint_mask": True}
        qc = None
        if self.with_qc:
            move_qc = rng.normal(size=(n_keys, 12)).astype(np.float32)
            enabled = np.zeros((n_keys, 12), dtype=bool)
            for group, (lo, hi) in _QC_SLICES.items():
                if group in self.qc_groups:
                    enabled[:, lo:hi] = True
            move_mask = enabled & (
                rng.random(size=(n_keys, 12)) > 0.1)
            graph_qc = rng.normal(size=(1,)).astype(np.float32)
            pair_qc = rng.normal(size=(n_pair_edges, 1)).astype(np.float32)
            qc = {
                "move_qc": move_qc, "move_mask": move_mask,
                "process_graph_qc": graph_qc,
                "process_graph_mask": np.asarray(
                    [["E" in self.qc_groups]], dtype=bool),
                "process_pair_qc": pair_qc,
                "process_pair_mask": np.full(
                    (n_pair_edges, 1), "Fp" in self.qc_groups, dtype=bool),
                "qc_schema": "eg11", "qc_groups": self.qc_groups}
        return FrameArrays(
            position=int(position), curve_id=f"synth-{position % 8:03d}",
            direction="forward", label_status="ok",
            forward_view=forward, supervision=supervision, qc=qc,
            sample_id=f"synth-{position}", stratum="start",
            intent_class="breaking", split="train")

    def draw_train_batch(self, update: int) -> GraphBatch:
        rng = np.random.default_rng(
            int(self.seed) * 1_000_003 + int(update) * 9_176)
        frames = [self._frame(rng, base)
                  for base in range(self.batch_graphs)]
        return collate_frames(frames, split="inner_train")

    def inner_val_batches(self, limit: int) -> list[GraphBatch]:
        rng = np.random.default_rng(int(self.seed) ^ 0x5EED53)
        frames = [self._frame(rng, 10_000 + i)
                  for i in range(min(int(limit), self.inner_val_graphs))]
        return [collate_frames(frames, split="inner_val")] if frames else []

    def identity(self) -> dict[str, str]:
        return {"source_manifest_sha256": "synthetic_dual_decoder_v1",
                "data_manifest_sha256": "synthetic_dual_decoder_v1",
                "split_sha256": "synthetic_dual_decoder_v1",
                "label_spec_sha256": "synthetic_dual_decoder_v1"}



@dataclass(frozen=True)
class CohortGraphSource(DualDecoderSource):
    """Real paired-cohort source (W1 assets) with an injected frame provider."""

    records: Sequence[Mapping[str, Any]]
    frame_provider: Callable[[Mapping[str, Any]], FrameArrays]
    seed: int = 17
    batch_curves: int = BATCH_CURVES
    frames_per_curve: int = FRAMES_PER_CURVE
    train_positions: Sequence[int] = ()
    inner_val_positions: Sequence[int] = ()
    qc_schema: str = "eg11"
    qc_groups: tuple[str, ...] = ()
    manifest_sha256: str = ""
    strata_index: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_train", len(self.train_positions))
        object.__setattr__(self, "n_inner_val", len(self.inner_val_positions))
        object.__setattr__(
            self, "_by_position",
            {int(r["position"]): r for r in self.records})

    def _build(self, positions: Sequence[int], split: str) -> GraphBatch:
        frames = [self.frame_provider(self._by_position[int(p)])
                  for p in positions]
        return collate_frames(frames, split=split)

    def draw_train_batch(self, update: int) -> GraphBatch:
        positions = self._positions_for_update(update)
        return self._build(positions, "inner_train")

    def _positions_for_update(self, update: int) -> list[int]:
        if self.strata_index is not None:
            return curve_batch_positions(
                self.strata_index, rng=update_rng(self.seed, int(update)),
                batch_curves=int(self.batch_curves))
        if self.train_positions:
            return [int(self.train_positions[
                (int(update) * 32 + i) % len(self.train_positions)])
                for i in range(min(32, len(self.train_positions)))]
        return list(range(min(32, len(self.records))))

    def inner_val_batches(self, limit: int) -> list[GraphBatch]:
        picks = list(self.inner_val_positions)[:int(limit)]
        if not picks:
            return []
        return [self._build(picks, "inner_val")]

    def identity(self) -> dict[str, str]:
        return {"source_manifest_sha256": self.manifest_sha256 or "cohort",
                "data_manifest_sha256": self.manifest_sha256 or "cohort",
                "split_sha256": self.manifest_sha256 or "cohort",
                "label_spec_sha256": "eg11"}


def stratified_source(*, records: Sequence[Any], frame_provider,
                      seed: int, curve_meta: Mapping[str, Any],
                      pool_curve_ids: Sequence[str],
                      qc_groups: tuple[str, ...] = ()) -> CohortGraphSource:
    """Build a real source with the frozen 8×4/2+2 sampler pools prebuilt."""
    from pes2ts_v5.data.curve_strata import v53mp_pool_split

    train, val = v53mp_pool_split(records, pool_curve_ids=pool_curve_ids,
                                  seed=int(seed))
    index = StrataIndex.build(records, train, curve_meta=curve_meta)
    return CohortGraphSource(
        records=records, frame_provider=frame_provider, seed=int(seed),
        train_positions=train, inner_val_positions=val,
        qc_groups=qc_groups, strata_index=index)


def load_slot_store(directory: str | Path):
    """Open a sharded/legacy slot store for QC-sidecar consumers."""
    from pes2ts_v5.data.dual_decoder_slots import read_slots

    return read_slots(directory)


__all__ = [
    "CohortGraphSource", "DualDecoderSource", "EDGE_PACK_DIM",
    "FORWARD_KEYS", "FrameArrays", "GraphBatch", "SUPERVISION_KEYS",
    "SyntheticDualDecoderSource", "collate_frames", "load_slot_store",
    "stratified_source",
]
