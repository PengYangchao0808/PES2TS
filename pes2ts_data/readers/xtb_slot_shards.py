"""Numpy-only reader for the sharded slot store (V6.1 QC sidecar).

The data zone must not import ``pes2ts_v5``, so this module re-implements the
*read* side of the engine-zone format ``v61_slot_shards_v1``
(``pes2ts_v5/data/slot_shards.py``): ~10k positions per uncompressed ``.npz``
shard, ``slots_manifest.json`` with per-shard SHA-256 and the full per-slot
digest list (``digest_root``).

Shard arrays: ``positions int64[n]``, ``direction uint8[n]``,
``slot_n_keys/slot_n_events int64[n]``, ``key_offsets/event_slot_offsets
int64[n+1]``, 6 key arrays to ``ΣK``, 5 event arrays to ``ΣM``,
``slot_digest S64[n]``.

Readers are strictly read-only; each shard is SHA-verified on load.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ._common import ReaderError

__all__ = ["SHARD_SCHEMA", "SHARD_MANIFEST_NAMES", "KEY_ARRAY_NAMES",
           "EVENT_ARRAY_NAMES", "SCALAR_ARRAY_NAMES", "SlotShardReaderError",
           "load_sharded_manifest", "iter_shard_blocks", "shard_positions"]

SHARD_SCHEMA = "v61_slot_shards_v1"
SHARD_MANIFEST_NAMES = ("slots_manifest.json", "slots_sharded_manifest.json")
KEY_ARRAY_NAMES = ("key_node_rows", "key_atomic_numbers", "key_positions", "key_basis",
                   "key_basis_mask", "key_graph_index")
EVENT_ARRAY_NAMES = ("event_pair_key_slots", "event_pair_node_rows", "event_sign",
                     "event_delta_b", "event_offsets")
SCALAR_ARRAY_NAMES = ("slot_n_keys", "slot_n_events")
DIRECTION_CODE = {"": 0, "forward": 1, "reverse": 2}
CODE_DIRECTION = {v: k for k, v in DIRECTION_CODE.items()}


class SlotShardReaderError(ReaderError):
    """Typed refusal for a corrupt/incomplete sharded slot store."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_path(directory: str | Path) -> Path:
    root = Path(directory)
    for name in SHARD_MANIFEST_NAMES:
        if (root / name).is_file():
            return root / name
    raise SlotShardReaderError("SLOT_SHARD_MANIFEST", f"no slot shard manifest under {root}")


def load_sharded_manifest(directory: str | Path, *, verify_manifest: bool = True,
                          verify_shards: bool = False) -> dict[str, Any]:
    """Load + validate the sharded manifest (optionally SHA-check every shard)."""
    root = Path(directory)
    path = _manifest_path(root)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SHARD_SCHEMA:
        raise SlotShardReaderError("SLOT_SHARD_SCHEMA",
                                   f"unexpected schema {doc.get('schema')!r}")
    if verify_manifest:
        expected = str(doc.get("manifest_sha256", ""))
        body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False).encode("utf-8")
        if expected and hashlib.sha256(canonical).hexdigest() != expected:
            raise SlotShardReaderError("SLOT_SHARD_MANIFEST", "manifest_sha256 mismatch")
    shards = list(doc.get("shards") or ())
    if not shards:
        raise SlotShardReaderError("SLOT_SHARD_EMPTY", "manifest has no shards")
    last = -1
    for row in shards:
        for key in ("file", "sha256", "first_position", "last_position", "n_positions"):
            if key not in row:
                raise SlotShardReaderError("SLOT_SHARD_ROW", f"shard row lacks {key!r}")
        if int(row["first_position"]) <= last:
            raise SlotShardReaderError("SLOT_SHARD_ORDER", "shard positions not ascending")
        last = int(row["last_position"])
        if verify_shards:
            target = root / str(row["file"])
            if not target.is_file() or _sha256(target) != str(row["sha256"]):
                raise SlotShardReaderError("SLOT_SHARD_CORRUPT",
                                           f"shard {row['file']} missing/stale SHA")
    doc["_path"] = str(path)
    return doc


def iter_shard_blocks(directory: str | Path, manifest: dict[str, Any] | None = None,
                      *, verify_shards: bool = True, verify_digest_root: bool = True
                      ) -> Iterator[dict[str, Any]]:
    """Yield one payload dict per shard (all shard arrays + the manifest row).

    Each yield contains every shard array, the decoded ``positions``, the
    manifest ``row`` and shard ``index``.  Read-only; nothing is cached.
    """
    root = Path(directory)
    doc = manifest or load_sharded_manifest(root, verify_shards=False)
    digests: list[str] = []
    for index, row in enumerate(doc["shards"]):
        path = root / str(row["file"])
        if verify_shards and _sha256(path) != str(row["sha256"]):
            raise SlotShardReaderError("SLOT_SHARD_CORRUPT", f"shard {row['file']} SHA mismatch")
        with np.load(str(path), allow_pickle=False) as payload:
            block = {name: payload[name] for name in payload.files}
        for name in ("positions", *KEY_ARRAY_NAMES, *EVENT_ARRAY_NAMES, *SCALAR_ARRAY_NAMES,
                     "key_offsets", "event_slot_offsets", "direction", "slot_digest"):
            if name not in block:
                raise SlotShardReaderError("SLOT_SHARD_ARRAY",
                                           f"{row['file']} lacks {name!r}")
        positions = np.asarray(block["positions"], dtype=np.int64)
        n = int(row["n_positions"])
        if positions.size != n or not np.all(np.diff(positions) > 0):
            raise SlotShardReaderError("SLOT_SHARD_ORDER", f"{row['file']}: positions invalid")
        if int(row["first_position"]) != int(positions[0]) or \
                int(row["last_position"]) != int(positions[-1]):
            raise SlotShardReaderError("SLOT_SHARD_ORDER", f"{row['file']}: manifest bounds")
        if np.any(np.diff(np.asarray(block["key_offsets"])) < 0) or \
                np.any(np.diff(np.asarray(block["event_slot_offsets"])) < 0):
            raise SlotShardReaderError("SLOT_SHARD_OFFSETS", f"{row['file']}: offsets not monotone")
        digests.extend(str(d).rstrip("\x00") for d in block["slot_digest"].tolist())
        yield {"index": index, "row": row, "positions": positions, "arrays": block}
    if verify_digest_root and doc.get("slot_digests"):
        stored = [str(d) for d in doc["slot_digests"]]
        if stored != digests:
            raise SlotShardReaderError("SLOT_SHARD_DIGEST",
                                       "manifest slot_digests != concatenated shard digests")
        root_sha = hashlib.sha256("".join(stored).encode()).hexdigest()
        if doc.get("digest_root") and root_sha != doc["digest_root"]:
            raise SlotShardReaderError("SLOT_SHARD_DIGEST", "digest_root mismatch")


def shard_positions(directory: str | Path, manifest: dict[str, Any] | None = None) -> np.ndarray:
    """All positions in ascending order, read from the shards."""
    parts = [block["positions"] for block in
             iter_shard_blocks(directory, manifest, verify_shards=False,
                               verify_digest_root=False)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
