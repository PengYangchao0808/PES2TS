
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from pes2ts_v5.models.dual_decoder.contracts import DualDecoderError


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

class ForwardShardStore:

    def __init__(self, directory: str | Path, *, verify: bool = True) -> None:
        self.directory = Path(directory)
        self.verify = bool(verify)
        path = self.directory / "forward_shards_manifest.json"
        if not path.is_file():
            raise DualDecoderError("A0_SHARD_MANIFEST", f"{path} missing")
        self.manifest = json.loads(path.read_text(encoding="utf-8"))
        self._cache: OrderedDict[int, dict] = OrderedDict()

    @property
    def schema(self) -> str:
        return str(self.manifest.get("schema", ""))

    def _load(self, shard_index: int) -> dict[str, np.ndarray]:
        cached = self._cache.get(int(shard_index))
        if cached is not None:
            self._cache.move_to_end(int(shard_index))
            return cached
        row = next(row for row in self.manifest["shards"]
                   if int(row["shard_index"]) == int(shard_index))
        path = self.directory / str(row["file"])
        if self.verify and _sha256(path) != row["sha256"]:
            raise DualDecoderError("A0_SHARD_CORRUPT",
                                   f"shard {row['file']} SHA mismatch")
        with np.load(str(path), allow_pickle=False) as payload:
            shard = {name: payload[name] for name in payload.files}
        self._cache[int(shard_index)] = shard
        while len(self._cache) > 3:
            self._cache.popitem(last=False)
        return shard

    def _shard_of(self, position: int) -> int:
        for row in self.manifest["shards"]:
            if int(row["position_first"]) <= int(position) <= \
                    int(row["position_last"]):
                return int(row["shard_index"])
        raise DualDecoderError("A0_SHARD_POSITION",
                               f"position {position} not in the store")

    def get(self, position: int) -> dict[str, Any]:
        shard = self._load(self._shard_of(int(position)))
        index = int(np.searchsorted(shard["positions"], int(position)))
        if index >= int(shard["positions"].size) or \
                int(shard["positions"][index]) != int(position):
            raise DualDecoderError("A0_SHARD_POSITION",
                                   f"position {position} missing")
        node_lo = int(shard["node_offsets"][index])
        node_hi = int(shard["node_offsets"][index + 1])
        edge_lo = int(shard["edge_offsets"][index])
        edge_hi = int(shard["edge_offsets"][index + 1])
        key_lo = int(shard["key_offsets"][index])
        key_hi = int(shard["key_offsets"][index + 1])
        ev_lo = int(shard["event_offsets"][index])
        ev_hi = int(shard["event_offsets"][index + 1])
        view = {
            "z": shard["z"][node_lo:node_hi],
            "pos": shard["pos"][node_lo:node_hi],
            "graph_index": np.zeros(node_hi - node_lo, dtype=np.int64),
            "is_key": shard["is_key"][node_lo:node_hi],
            "degK": shard["degK"][node_lo:node_hi],
            "intent_role": shard["intent_role"][node_lo:node_hi],
            "edge_index": shard["edge_index"][:, edge_lo:edge_hi] - node_lo,
            "edge_attr": shard["edge_attr"][edge_lo:edge_hi],
            "b_src": shard["b_src"][edge_lo:edge_hi],
            "b_tgt": shard["b_tgt"][edge_lo:edge_hi],
            "delta_b_intent": shard["delta_b_intent"][edge_lo:edge_hi],
            "abs_delta": shard["abs_delta"][edge_lo:edge_hi],
            "is_changed": shard["is_changed"][edge_lo:edge_hi],
            "cv_target_delta": shard["cv_target_delta"][index:index + 1],
            "signed_intent": shard["signed_intent"][index:index + 1],
            "key_index": shard["key_index"][key_lo:key_hi] - node_lo,
            "pair_index": shard["pair_index"][:, ev_lo:ev_hi] - node_lo,
        }
        supervision = {
            "q_true": shard["q_true"][index],
            "q_mask": shard["q_mask"][index],
            "y_endpoint": shard["y_endpoint"][index],
            "endpoint_mask": shard["endpoint_mask"][index],
            "direction": str(shard["direction"][index]),
        }
        return {"view": view, "supervision": supervision,
                "position": int(position)}

class MemmapForwardStore:

    KEY_ARRAYS = ("key_node_rows", "key_atomic_numbers", "key_positions",
                  "key_basis", "key_basis_mask", "key_graph_index")
    EVENT_ARRAYS = ("event_pair_key_slots", "event_pair_node_rows",
                    "event_sign", "event_delta_b", "event_offsets")

    def __init__(self, directory: str | Path, *, verify: bool = True) -> None:
        self.directory = Path(directory)
        path = self.directory / "forward_memmap_manifest.json"
        if not path.is_file():
            raise DualDecoderError(
                "A0_MEMMAP_MANIFEST", f"{path} missing")
        self.manifest = json.loads(path.read_text(encoding="utf-8"))
        self.verify = bool(verify)
        load = np.load
        self.arrays = {
            name: load(self.directory / f"{name}.npy", mmap_mode="r")
            for name in (*self.manifest["arrays"].keys(),
                         *self.manifest["offset_names"])
        }
        self.positions = np.load(self.directory / "positions.npy",
                                 mmap_mode="r")
        self.direction = np.load(self.directory / "direction.npy",
                                 mmap_mode="r")

    @property
    def schema(self) -> str:
        return str(self.manifest.get("schema", ""))

    @property
    def n_positions(self) -> int:
        return int(self.manifest["n_positions"])

    def _index(self, position: int) -> int:
        index = int(np.searchsorted(self.positions, int(position)))
        if index >= int(self.positions.size) or \
                int(self.positions[index]) != int(position):
            raise DualDecoderError("A0_MEMMAP_POSITION",
                                   f"position {position} not in the store")
        return index

    def get(self, position: int) -> dict[str, Any]:
        arrays = self.arrays
        index = self._index(int(position))
        node_lo = int(arrays["node_offsets"][index])
        node_hi = int(arrays["node_offsets"][index + 1])
        edge_lo = int(arrays["edge_offsets"][index])
        edge_hi = int(arrays["edge_offsets"][index + 1])
        key_lo = int(arrays["key_offsets"][index])
        key_hi = int(arrays["key_offsets"][index + 1])
        ev_lo = int(arrays["event_offsets"][index])
        ev_hi = int(arrays["event_offsets"][index + 1])
        view = {
            "z": np.array(arrays["z"][node_lo:node_hi]),
            "pos": np.array(arrays["pos"][node_lo:node_hi]),
            "graph_index": np.zeros(node_hi - node_lo, dtype=np.int64),
            "is_key": np.array(arrays["is_key"][node_lo:node_hi]),
            "degK": np.array(arrays["degK"][node_lo:node_hi]),
            "intent_role": np.array(arrays["intent_role"][node_lo:node_hi]),
            "edge_index": np.asarray(
                arrays["edge_index"][:, edge_lo:edge_hi]) - node_lo,
            "edge_attr": np.array(arrays["edge_attr"][edge_lo:edge_hi]),
            "b_src": np.array(arrays["b_src"][edge_lo:edge_hi]),
            "b_tgt": np.array(arrays["b_tgt"][edge_lo:edge_hi]),
            "delta_b_intent": np.array(
                arrays["delta_b_intent"][edge_lo:edge_hi]),
            "abs_delta": np.array(arrays["abs_delta"][edge_lo:edge_hi]),
            "is_changed": np.array(arrays["is_changed"][edge_lo:edge_hi]),
            "cv_target_delta": np.array(
                arrays["cv_target_delta"][index:index + 1]),
            "signed_intent": np.array(
                arrays["signed_intent"][index:index + 1]),
            "key_index": np.array(
                arrays["key_index"][key_lo:key_hi]) - node_lo,
            "pair_index": np.asarray(
                arrays["pair_index"][:, ev_lo:ev_hi]) - node_lo,
        }
        supervision = {
            "q_true": float(arrays["q_true"][index]),
            "q_mask": bool(arrays["q_mask"][index]),
            "y_endpoint": float(arrays["y_endpoint"][index]),
            "endpoint_mask": bool(arrays["endpoint_mask"][index]),
            "direction": "forward" if int(self.direction[index]) == 1
            else "reverse",
        }
        return {"view": view, "supervision": supervision,
                "position": int(position)}
