
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pes2ts_v5.data.a0_forward_store import (
    ForwardShardStore,
    MemmapForwardStore,
)
from pes2ts_v5.data.dual_decoder_batches import (
    DualDecoderSource,
    FrameArrays,
    GraphBatch,
    collate_frames,
)
from pes2ts_v5.models.dual_decoder.contracts import DualDecoderError

FORWARD_SHARD_SCHEMA = "v61_a0_forward_shards_v1"
COHORT_SCHEMA = "v61_a0_forward_cohort_v1"

def _sha256(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

class A0ShardCohortSource(DualDecoderSource):

    def __init__(self, manifest_path: str | Path, *, batch_graphs: int = 32,
                 verify: bool = True) -> None:
        path = Path(manifest_path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != COHORT_SCHEMA:
            raise DualDecoderError(
                "A0_COHORT_SCHEMA",
                f"unsupported cohort manifest schema {doc.get('schema')!r}")
        if not bool(doc.get("shard_store_complete", False)):
            raise DualDecoderError(
                "A0_COHORT_INCOMPLETE",
                "forward-view shard store is not complete; finish the batched "
                "export before starting A0 pretraining")
        self.directory = path.parent
        self.doc = doc
        self.seed = int(doc.get("seed", 17))
        self.batch_graphs = int(batch_graphs)
        if doc.get("store_kind") == "memmap" or doc.get("memmap_dir"):
            self.store = MemmapForwardStore(
                doc.get("memmap_dir") or doc["shard_dir"], verify=verify)
            self._memmap = True
        else:
            self.store = ForwardShardStore(doc["shard_dir"], verify=verify)
            self._memmap = False
        self.train_positions = np.sort(np.load(
            self.directory / doc["train_positions_file"]))
        self.inner_val_positions = np.sort(np.load(
            self.directory / doc["inner_val_positions_file"]))
        self.n_train = int(self.train_positions.size)
        self.n_inner_val = int(self.inner_val_positions.size)
        self._train_by_shard: dict[int, np.ndarray] = {}
        self._val_by_shard: dict[int, np.ndarray] = {}
        for row in self.store.manifest.get("shards", []):
            first = int(row["position_first"])
            last = int(row["position_last"])
            lo = int(np.searchsorted(self.train_positions, first))
            hi = int(np.searchsorted(self.train_positions, last, side="right"))
            if hi > lo:
                self._train_by_shard[int(row["shard_index"])] = \
                    self.train_positions[lo:hi]
            lo = int(np.searchsorted(self.inner_val_positions, first))
            hi = int(np.searchsorted(self.inner_val_positions, last,
                                     side="right"))
            if hi > lo:
                self._val_by_shard[int(row["shard_index"])] = \
                    self.inner_val_positions[lo:hi]
        self._train_shards = np.asarray(sorted(self._train_by_shard),
                                        dtype=np.int64)
        self.batch_sampling = (str(getattr(self, "batch_sampling", None))
                               if getattr(self, "batch_sampling", None)
                               else "random32")
        self.curves_per_batch = int(getattr(self, "curves_per_batch", 8))
        self.frames_per_curve = int(getattr(self, "frames_per_curve", 4))
        self._group_of_store = self._load_group_keys()
        self._train_groups = self._build_train_groups()

    def _load_group_keys(self) -> list[str]:
        import pyarrow.parquet as pq
        split = Path("/pes2ts_datastore/03_feature_cache/"
                     "v61_eg11_pool50k_frame_v1/cohort/"
                     "inner_split_s17.parquet")
        if not split.is_file():
            return []
        table = pq.read_table(str(split), columns=[
            "position", "curve_id", "intent_direction"])
        pos = table["position"].to_numpy().astype(np.int64)
        curves = table["curve_id"].to_pylist()
        dirs = table["intent_direction"].to_pylist()
        lookup = {int(pos[i]): f"{curves[i]}|{dirs[i]}"
                  for i in range(len(pos))}
        store_positions = np.asarray(self.store.positions, dtype=np.int64)
        return [lookup.get(int(p), f"?-{int(p)}|unknown")
                for p in store_positions.tolist()]

    def _build_train_groups(self) -> dict[str, np.ndarray]:
        if not self._group_of_store:
            return {}
        store_positions = np.asarray(self.store.positions, dtype=np.int64)
        index = {int(p): i for i, p in enumerate(
            store_positions.tolist())}
        groups: dict[str, list[int]] = {}
        for position in self.train_positions.tolist():
            idx = index.get(int(position))
            if idx is not None:
                groups.setdefault(self._group_of_store[idx], []).append(
                    int(position))
        return {key: np.asarray(values, dtype=np.int64)
                for key, values in groups.items() if len(values) >= 4}

    def _frame(self, position: int) -> FrameArrays:
        record = self.store.get(int(position))
        view = record["view"]
        supervision = record["supervision"]
        n_keys = int(view["key_index"].size)
        n_events = int(view["pair_index"].shape[1])
        supervision_full = {
            "y_teacher": np.zeros((n_keys, 3), dtype=np.float32),
            "pair_index": np.asarray(view["pair_index"], dtype=np.int64),
            "pair_edit": np.zeros(n_events, dtype=np.float32),
            "frame_weight": np.asarray(1.0, dtype=np.float32),
            "q_true": np.asarray(supervision["q_true"], dtype=np.float32),
            "q_mask": np.asarray(supervision["q_mask"], dtype=bool),
            "y_endpoint": np.asarray(supervision["y_endpoint"],
                                     dtype=np.float32),
            "endpoint_mask": np.asarray(supervision["endpoint_mask"],
                                        dtype=bool),
        }
        return FrameArrays(
            position=int(position), curve_id=f"pos-{int(position)}",
            group_key=self._group_key(int(position)),
            direction=supervision["direction"], label_status="ok",
            forward_view=view, supervision=supervision_full,
            sample_id=f"pos-{int(position)}", split="a0")

    def _group_key(self, position: int) -> str:
        if not self._group_of_store:
            return ""
        idx = int(np.searchsorted(np.asarray(self.store.positions,
                                             dtype=np.int64),
                                  int(position)))
        return self._group_of_store[idx] if idx < len(
            self._group_of_store) else ""

    def _batch(self, positions: np.ndarray, split: str) -> GraphBatch:
        frames = [self._frame(int(p)) for p in positions.tolist()]
        return collate_frames(frames, split=split)

    def draw_train_batch(self, update: int) -> GraphBatch:
        if (str(getattr(self, "batch_sampling", "random32"))
                == "curve_coherent" and self._train_groups):
            rng = np.random.default_rng(
                int(self.seed) * 1_000_003 + int(update) * 9_176)
            keys = list(self._train_groups)
            picks = rng.choice(len(keys), size=min(self.curves_per_batch,
                                                   len(keys)), replace=False)
            positions: list[int] = []
            for index in picks.tolist():
                pool = self._train_groups[keys[int(index)]]
                take = min(self.frames_per_curve, int(pool.size))
                chosen = rng.choice(pool, size=take,
                                    replace=take < self.frames_per_curve)
                positions.extend(int(p) for p in chosen.tolist())
            target = int(self.batch_graphs)
            while len(positions) < target:
                positions.append(int(rng.choice(positions)))
            return self._batch(np.sort(np.asarray(positions[:target],
                                                 dtype=np.int64)), "a0_train")
        rng = np.random.default_rng(
            int(self.seed) * 1_000_003 + int(update) * 9_176)
        if self._memmap:
            replace = self.n_train < self.batch_graphs
            picks = np.sort(rng.choice(self.train_positions,
                                       size=self.batch_graphs,
                                       replace=replace))
            return self._batch(picks, "a0_train")
        shard_index = int(rng.choice(self._train_shards))
        pool = self._train_by_shard[shard_index]
        replace = pool.size < self.batch_graphs
        picks = rng.choice(pool, size=self.batch_graphs, replace=replace)
        picks = np.sort(np.asarray(picks, dtype=np.int64))
        return self._batch(picks, "a0_train")

    def _draw_curve_coherent(self, update: int) -> GraphBatch:
        rng = np.random.default_rng(
            int(self.seed) * 1_000_003 + int(update) * 9_176)
        keys = list(self._train_groups)
        picks = rng.choice(len(keys), size=min(self.curves_per_batch,
                                               len(keys)), replace=False)
        positions: list[int] = []
        for index in picks.tolist():
            pool = self._train_groups[keys[int(index)]]
            take = min(self.frames_per_curve, int(pool.size))
            chosen = rng.choice(pool, size=take,
                                replace=take < self.frames_per_curve)
            positions.extend(int(p) for p in chosen.tolist())
        target = int(self.batch_graphs)
        while len(positions) < target:
            positions.append(int(rng.choice(positions)))
        return self._batch(np.sort(np.asarray(positions[:target],
                                              dtype=np.int64)), "a0_train")

    def inner_val_batches(self, limit: int) -> list[GraphBatch]:
        if self.n_inner_val == 0:
            return []
        if self._memmap:
            size = min(int(limit), self.n_inner_val)
            picks = np.sort(self.inner_val_positions[:size])
            return [self._batch(picks, "a0_inner_val")]
        shard_index = int(sorted(self._val_by_shard)[0])
        pool = self._val_by_shard[shard_index]
        size = min(int(limit), int(pool.size))
        picks = np.sort(pool[:size])
        return [self._batch(picks, "a0_inner_val")]

    def identity(self) -> dict[str, str]:
        return {
            "source_manifest_sha256": str(self.doc.get(
                "shard_manifest_sha256", "")),
            "data_manifest_sha256": _sha256(
                Path(self.doc["shard_manifest"])),
            "split_sha256": str(self.doc.get("split_parquet_sha256", "")),
            "label_spec_sha256": "idx_v2_labels_v52+labels_ep",
            "cohort_manifest": str(self.directory),
            "seed": str(self.seed),
        }

__all__ = ["A0ShardCohortSource", "ForwardShardStore",
           "MemmapForwardStore"]
