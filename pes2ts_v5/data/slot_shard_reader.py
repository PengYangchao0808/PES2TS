"""Sharded + legacy slot readers (numpy only).

The format is written by :mod:`pes2ts_v5.data.slot_shard_writer`: ~10k positions
per uncompressed npz shard, per-shard SHA-256 and a per-slot ``slot_digest``
(recipe recorded in the manifest).  This module is torch-free so the data zone
can consume the store without importing the training stack::

    store = SlotShardReader(directory)      # or read_slots(directory)
    store.positions                         # int64 ascending
    contract = store.get(position)          # 13 arrays + metadata/digest
    for contract in store.iter_slots(): ...

A legacy per-position directory (``slots_manifest.json`` schema
``pes2ts_v6_dual_decoder_slots_v1`` + ``pos_<position>.npz``) is still readable
through :class:`LegacySlotStore` (migration fallback).
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from pes2ts_v5.data.slot_shard_format import (
    CODE_DIRECTION,
    CONTRACT_ARRAY_NAMES,
    EVENT_ARRAY_NAMES,
    KEY_ARRAY_NAMES,
    LEGACY_SCHEMA,
    SHARD_SCHEMA,
    SlotShardError,
    contract_digest,
    sha256_file,
)


def _load_manifest(directory: Path) -> dict[str, Any]:
    candidates = (directory / "slots_manifest.json",
                  directory / "slots_sharded_manifest.json")
    path = next((candidate for candidate in candidates if candidate.is_file()),
                None)
    if path is None:
        raise SlotShardError("SLOT_SHARD_MANIFEST",
                             f"no slot manifest under {directory}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = manifest.get("manifest_sha256", "")
    if expected:
        body = {key: value for key, value in manifest.items()
                if key != "manifest_sha256"}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != expected:
            raise SlotShardError("SLOT_SHARD_MANIFEST",
                                 f"manifest_sha256 mismatch in {path}")
    return manifest


@dataclass
class SlotShardStore:
    """Read-only sharded slot store (binary-search lookup + 2-shard LRU)."""

    directory: Path
    manifest: dict[str, Any]
    verify: bool = True
    _cache: OrderedDict = field(default_factory=OrderedDict)

    @property
    def schema(self) -> str:
        return str(self.manifest.get("schema", ""))

    @property
    def n_positions(self) -> int:
        return int(self.manifest.get("n_positions", 0))

    @property
    def positions(self) -> np.ndarray:
        return np.asarray([int(row["position_first"])
                           for row in self.manifest.get("shards", [])],
                          dtype=np.int64) if not self.manifest.get("shards") \
            else self._positions()

    def _positions(self) -> np.ndarray:
        positions: list[int] = []
        for row in self.manifest["shards"]:
            positions.extend(
                self._load(int(row["position_first"]))["positions"].tolist())
        return np.asarray(positions, dtype=np.int64)

    def _find_shard(self, position: int) -> dict[str, Any] | None:
        shards = self.manifest.get("shards", [])
        low, high = 0, len(shards) - 1
        while low <= high:
            mid = (low + high) // 2
            row = shards[mid]
            first = int(row.get("position_first", row.get("first_position")))
            last = int(row.get("position_last", row.get("last_position")))
            if position < first:
                high = mid - 1
            elif position > last:
                low = mid + 1
            else:
                return row
        return None

    def _load(self, first_position: int) -> dict[str, np.ndarray]:
        cached = self._cache.get(first_position)
        if cached is not None:
            self._cache.move_to_end(first_position)
            return cached
        row = next(row for row in self.manifest["shards"]
                   if int(row.get("position_first",
                                  row.get("first_position")))
                   == int(first_position))
        path = self.directory / str(row["file"])
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            raise SlotShardError("SLOT_SHARD_CORRUPT",
                                 f"shard {row['file']} SHA mismatch")
        with np.load(str(path), allow_pickle=False) as payload:
            shard = {name: payload[name] for name in payload.files}
        self._cache[first_position] = shard
        while len(self._cache) > 2:
            self._cache.popitem(last=False)
        return shard

    def get(self, position: int, *, verify: bool | None = None
            ) -> dict[str, Any]:
        check = self.verify if verify is None else bool(verify)
        row = self._find_shard(int(position))
        if row is None:
            raise SlotShardError("SLOT_SHARD_POSITION",
                                 f"position {position} not in the store")
        shard = self._load(int(row.get("position_first",
                                       row.get("first_position"))))
        index = int(np.searchsorted(shard["positions"], int(position)))
        if index >= int(shard["positions"].size) or \
                int(shard["positions"][index]) != int(position):
            raise SlotShardError("SLOT_SHARD_POSITION",
                                 f"position {position} missing from shard")
        key_lo = int(shard["key_offsets"][index])
        key_hi = int(shard["key_offsets"][index + 1])
        ev_lo = int(shard["event_slot_offsets"][index])
        ev_hi = int(shard["event_slot_offsets"][index + 1])
        contract: dict[str, Any] = {
            "position": int(position),
            "direction": CODE_DIRECTION[int(shard["direction"][index])],
            "slot_digest": bytes(shard["slot_digest"][index]).decode(
                "ascii").rstrip("\x00"),
            "slot_n_keys": int(shard["slot_n_keys"][index]),
            "slot_n_events": int(shard["slot_n_events"][index]),
        }
        for name in KEY_ARRAY_NAMES:
            contract[name] = shard[name][key_lo:key_hi]
        for name in EVENT_ARRAY_NAMES:
            contract[name] = shard[name][ev_lo:ev_hi]
        if check:
            arrays = {name: contract[name] for name in CONTRACT_ARRAY_NAMES}
            if contract_digest(arrays) != contract["slot_digest"]:
                raise SlotShardError(
                    "SLOT_SHARD_DIGEST",
                    f"position {position}: per-slot digest mismatch")
        return contract

    def iter_contracts(self, *, verify: bool | None = None
                       ) -> Iterator[dict[str, Any]]:
        check = self.verify if verify is None else bool(verify)
        for row in self.manifest.get("shards", []):
            shard = self._load(int(row.get("position_first",
                                           row.get("first_position"))))
            for position in shard["positions"].tolist():
                yield self.get(int(position), verify=check)


class LegacySlotStore:
    """Migration fallback for the legacy per-position ``slots/`` directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        manifest_path = self.directory / "slots_manifest.json"
        if not manifest_path.is_file():
            raise SlotShardError("SLOT_SHARD_MANIFEST",
                                 f"{manifest_path} not found")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != LEGACY_SCHEMA:
            raise SlotShardError("SLOT_SHARD_SCHEMA",
                                 f"unknown legacy schema "
                                 f"{self.manifest.get('schema')!r}")
        self._rows = {int(row["position"]): row
                      for row in self.manifest.get("rows", [])}

    @property
    def n_positions(self) -> int:
        return len(self._rows)

    @property
    def positions(self) -> np.ndarray:
        return np.asarray(sorted(self._rows), dtype=np.int64)

    def get(self, position: int, *, verify: bool = True) -> dict[str, Any]:
        row = self._rows.get(int(position))
        if row is None:
            raise SlotShardError("SLOT_SHARD_POSITION",
                                 f"position {position} not in legacy store")
        with np.load(str(self.directory / row["file"]),
                     allow_pickle=False) as payload:
            contract = {name: payload[name] for name in payload.files}
        contract.update({"position": int(position),
                         "slot_digest": str(row.get("slot_digest", ""))})
        if verify and contract["slot_digest"]:
            arrays = {name: contract[name] for name in CONTRACT_ARRAY_NAMES
                      if name in contract}
            if contract_digest(arrays) != contract["slot_digest"]:
                raise SlotShardError(
                    "SLOT_SHARD_DIGEST",
                    f"position {position}: legacy slot digest mismatch")
        return contract

    def iter_contracts(self, *, verify: bool = True) -> Iterator[dict[str, Any]]:
        for position in sorted(self._rows):
            yield self.get(int(position), verify=verify)


class SlotShardReader:
    """Convenience reader: ``SlotShardReader(directory)`` → store methods."""

    def __init__(self, directory: str | Path, *, verify: bool = True) -> None:
        self._store = read_slots(directory, verify=verify)

    @property
    def manifest(self) -> dict[str, Any]:
        return self._store.manifest

    @property
    def positions(self) -> np.ndarray:
        return self._store.positions

    @property
    def n_positions(self) -> int:
        return self._store.n_positions

    def get(self, position: int, *, verify: bool = True) -> dict[str, Any]:
        return self._store.get(position, verify=verify)

    def iter_slots(self, *, verify: bool = True) -> Iterator[dict[str, Any]]:
        yield from self._store.iter_contracts(verify=verify)

    def iter_contracts(self, *, verify: bool = True) -> Iterator[dict[str, Any]]:
        yield from self._store.iter_contracts(verify=verify)


def read_slots(path: str | Path, *, verify: bool = True):
    """Unified slot reader.

    * single ``.npz`` file → ``dict[str, np.ndarray]``;
    * ``v61_slot_shards_v1`` directory → :class:`SlotShardStore`;
    * legacy per-position directory → :class:`LegacySlotStore`.
    """
    target = Path(path)
    if target.is_file():
        with np.load(str(target), allow_pickle=False) as payload:
            return {name: payload[name] for name in payload.files}
    manifest = _load_manifest(target)
    if manifest.get("schema") == SHARD_SCHEMA:
        return SlotShardStore(target, manifest, verify=verify)
    return LegacySlotStore(target)


__all__ = [
    "LegacySlotStore", "SlotShardReader", "SlotShardStore", "read_slots",
]
