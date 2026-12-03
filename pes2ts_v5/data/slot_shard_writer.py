"""Atomic, resume-safe shard writer for slot contracts (numpy only).

API (stable — W1 repacks the 1,147,384 legacy slots with it)::

    writer = SlotShardWriter(out_dir, shard_size=10000,
                             source_sha256=..., store_build_id=...)
    writer.add(contract)        # contract = 13 arrays + metadata/digest
    writer.add_many(contracts)
    manifest = writer.close()   # dict, also written to slots_manifest.json

Each shard is written atomically (temp + rename) and the manifest is updated
incrementally (``complete=false``); on reopen completed shards are SHA-verified
and skipped, so a crash is resumable.  The manifest carries the exact
``digest_recipe`` and ``hot_layout`` classification W3 certifies against.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pes2ts_v5.data.slot_shard_format import (
    CONTRACT_ARRAY_NAMES,
    DEFAULT_SHARD_SIZE,
    DIGEST_RECIPE,
    DIRECTION_CODE,
    EVENT_ARRAY_NAMES,
    KEY_ARRAY_NAMES,
    SCALAR_ARRAY_NAMES,
    SHARD_SCHEMA,
    SLOT_CONTRACT,
    SlotShardError,
    normalize_contract,
    sha256_file,
    stack_contracts,
)

#: Frozen slot → stage-2 hot-tensor layout (W3 certification contract).
HOT_LAYOUT: dict[str, Any] = {
    "Fp": {
        "shape": "[M,1] per position; event axis = canonical key-slot pairs",
        "columns": ["event_sign*((F[i]-F[j])·unit(event_offsets))/2"],
        "order": ("project the ORIGINAL physical forces on unit(event_offsets) "
                  "with sign(event_delta_b) first, THEN asinh(v/s_Fp); no "
                  "radial compression before the projection"),
        "scale": "s_Fp fitted on inner-train (CRG equal-weight median)",
    },
    "Fk": {
        "shape": "[K,9] per position",
        "columns": ["asinh(||F||/s_Fk)", "u0-projection(ch0, placeholder)",
                    "basis_projection(ch1)", "basis_projection(ch2)",
                    "basis_projection(ch3)", "basis_projection(ch4)",
                    "basis_projection(ch5)", "basis_projection(ch6)",
                    "basis_projection(ch7)"],
        "order": ("column 0 = radial compression of the raw key force norm; "
                  "columns 1..7 = asinh(F_tilde · unit(key_basis ch_k)) where "
                  "F_tilde is the radially-compressed force; column 1 (u0/a_ref "
                  "projection) has mask false because key_v channel 0 needs the "
                  "encoder output and is not in the NPZ"),
        "scale": "s_Fk from normalization_<seed>.json::channels.Fk_norm.scale",
        "mask": "key_basis_mask & ||key_basis||>1e-12; ch0 false",
    },
    "Fe": {
        "shape": "[1] per position",
        "columns": ["asinh(sqrt(mean_{{j not in K}} ||F_j||^2)/s_Fe)"],
        "order": ("environment RMS over atoms NOT in key_node_rows, then "
                  "asinh; no per-atom compression first"),
        "scale": "s_Fe fitted on inner-train",
    },
}
OFFSET_NAMES: tuple[str, ...] = ("key_offsets", "event_slot_offsets")


class SlotShardWriter:
    """Append contracts into fixed-size, atomic, resume-safe shards."""

    def __init__(self, out_dir: str | Path, *, shard_size: int = DEFAULT_SHARD_SIZE,
                 source_sha256: Mapping[str, str] | None = None,
                 store_build_id: str = "",
                 extra_manifest: Mapping[str, Any] | None = None) -> None:
        if int(shard_size) < 1:
            raise SlotShardError("SLOT_SHARD_SIZE", "shard_size must be >= 1")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        self.store_build_id = str(store_build_id)
        self.source_sha256 = dict(source_sha256 or {})
        self.extra_manifest = dict(extra_manifest or {})
        self._buffer: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = []
        self._shards: list[dict[str, Any]] = []
        self._digests: list[str] = []
        self._last_position = -1
        self._closed = False
        self._resume()

    # -- resume ------------------------------------------------------------
    def _manifest_path(self) -> Path:
        return self.out_dir / "slots_manifest.json"

    def _alias_path(self) -> Path:
        return self.out_dir / "slots_sharded_manifest.json"

    def _resume(self) -> None:
        path = self._manifest_path() if self._manifest_path().is_file() \
            else self._alias_path()
        if not path.is_file():
            return
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != SHARD_SCHEMA:
            raise SlotShardError(
                "SLOT_SHARD_SCHEMA",
                f"existing manifest schema {manifest.get('schema')!r}")
        self._shards = [dict(row) for row in manifest.get("shards", [])]
        for row in self._shards:
            shard = self.out_dir / str(row["file"])
            if not shard.is_file() or sha256_file(shard) != row["sha256"]:
                raise SlotShardError(
                    "SLOT_SHARD_CORRUPT",
                    f"completed shard {row['file']} is missing or its SHA is "
                    "stale; repair the store before resuming")
        self._last_position = (int(self._shards[-1]["last_position"])
                               if self._shards else -1)
        self._digests = list(manifest.get("slot_digests", []))

    # -- append ------------------------------------------------------------
    def add(self, contract: Mapping[str, Any]) -> None:
        if self._closed:
            raise SlotShardError("SLOT_SHARD_CLOSED", "writer is closed")
        metadata, arrays = normalize_contract(contract)
        position = metadata["position"]
        if position <= self._last_position:
            raise SlotShardError(
                "SLOT_SHARD_ORDER",
                f"positions must be strictly ascending: {position} after "
                f"{self._last_position}")
        self._last_position = position
        self._digests.append(metadata["slot_digest"])
        self._buffer.append((metadata, arrays))
        if len(self._buffer) >= self.shard_size:
            self._flush()

    def add_many(self, contracts: Sequence[Mapping[str, Any]]) -> None:
        for contract in contracts:
            self.add(contract)

    # -- shards ------------------------------------------------------------
    def _flush(self) -> None:
        if not self._buffer:
            return
        index = len(self._shards)
        metadata = [item[0] for item in self._buffer]
        arrays = [item[1] for item in self._buffer]
        payload = stack_contracts(metadata, arrays)
        name = f"shard_{index:06d}.npz"
        target = self.out_dir / name
        temp = self.out_dir / f".{name}.tmp"
        with temp.open("wb") as handle:
            np.savez(handle, **payload)
        temp.replace(target)
        row = {
            "file": name,
            "first_position": int(metadata[0]["position"]),
            "last_position": int(metadata[-1]["position"]),
            "position_first": int(metadata[0]["position"]),
            "position_last": int(metadata[-1]["position"]),
            "n": len(metadata), "n_positions": len(metadata),
            "sha256": sha256_file(target), "bytes": int(target.stat().st_size),
            "n_keys_sum": int(payload["slot_n_keys"].sum()),
            "n_events_sum": int(payload["slot_n_events"].sum()),
        }
        self._shards.append(row)
        self._buffer.clear()
        self._write_manifest(final=False)
        print(f"[slot_shards] {name} n={row['n']} "
              f"pos={row['position_first']}..{row['position_last']}", flush=True)

    def _write_manifest(self, *, final: bool) -> None:
        contract = dict(SLOT_CONTRACT)
        contract["store_build_id"] = self.store_build_id
        contract["hot_layout"] = HOT_LAYOUT
        body = {
            "schema": SHARD_SCHEMA,
            "shard_size": self.shard_size,
            "shard_count": len(self._shards),
            "store_build_id": self.store_build_id,
            "n_positions": int(len(self._digests)),
            "shards": self._shards,
            "array_names": list(CONTRACT_ARRAY_NAMES),
            "offset_names": list(OFFSET_NAMES),
            "shard_array_names": [
                "positions", "direction", *SCALAR_ARRAY_NAMES, *OFFSET_NAMES,
                *KEY_ARRAY_NAMES, *EVENT_ARRAY_NAMES, "slot_digest"],
            "basis_channels": list(SLOT_CONTRACT["basis_channels"]),
            "ch0_requires_u0": True,
            "digest_recipe": dict(DIGEST_RECIPE),
            "hot_layout": dict(HOT_LAYOUT),
            "slot_contract": contract,
            "slot_digests": self._digests if final else [],
            "slot_digest_root": (
                __import__("hashlib").sha256(
                    "".join(self._digests).encode()).hexdigest() if final else ""),
            "stage1_manifest_sha256": self.source_sha256.get(
                "stage1_manifest_sha256", ""),
            "source_sha256": dict(self.source_sha256),
            "direction_code": dict(DIRECTION_CODE),
            "complete": bool(final),
        }
        for key, value in self.extra_manifest.items():
            if key in body or key in ("manifest_sha256", "schema"):
                raise SlotShardError(
                    "SLOT_SHARD_MANIFEST_KEY",
                    f"extra_manifest key {key!r} collides with a reserved "
                    "manifest field")
            body[key] = value
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False).encode("utf-8")
        body["manifest_sha256"] = __import__("hashlib").sha256(
            canonical).hexdigest()
        encoded = json.dumps(body, ensure_ascii=False,
                             separators=(",", ":")) + "\n"
        temp = self._manifest_path().with_suffix(".json.tmp")
        temp.write_text(encoded, encoding="utf-8")
        temp.replace(self._manifest_path())
        self._alias_path().write_text(encoded, encoding="utf-8")

    def close(self) -> dict[str, Any]:
        if self._closed:
            raise SlotShardError("SLOT_SHARD_CLOSED", "writer already closed")
        self._flush()
        self._closed = True
        self._write_manifest(final=True)
        return json.loads(self._manifest_path().read_text(encoding="utf-8"))

    def __enter__(self) -> "SlotShardWriter":
        return self

    def __exit__(self, *exc_info: object) -> bool:
        if not self._closed:
            self.close()
        return False


__all__ = ["HOT_LAYOUT", "OFFSET_NAMES", "SlotShardWriter"]
