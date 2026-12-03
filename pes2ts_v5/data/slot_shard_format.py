"""Shard format constants, contract normalization and the digest recipe.

Torch-free.  Split out of :mod:`pes2ts_v5.data.slot_shards` (350-line gate);
the writer lives in :mod:`pes2ts_v5.data.slot_shard_writer`, the readers in
:mod:`pes2ts_v5.data.slot_shard_reader`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

SHARD_SCHEMA: Final[str] = "v61_slot_shards_v1"
LEGACY_SCHEMA: Final[str] = "pes2ts_v6_dual_decoder_slots_v1"
DEFAULT_SHARD_SIZE: Final[int] = 10_000
DIRECTION_CODE: Final[dict[str, int]] = {"": 0, "forward": 1, "reverse": 2}
CODE_DIRECTION: Final[dict[int, str]] = {value: key for key, value in
                                         DIRECTION_CODE.items()}
KEY_ARRAY_NAMES: Final[tuple[str, ...]] = (
    "key_node_rows", "key_atomic_numbers", "key_positions", "key_basis",
    "key_basis_mask", "key_graph_index")
EVENT_ARRAY_NAMES: Final[tuple[str, ...]] = (
    "event_pair_key_slots", "event_pair_node_rows", "event_sign",
    "event_delta_b", "event_offsets")
SCALAR_ARRAY_NAMES: Final[tuple[str, ...]] = ("slot_n_keys", "slot_n_events")
CONTRACT_ARRAY_NAMES: Final[tuple[str, ...]] = (
    *KEY_ARRAY_NAMES, *EVENT_ARRAY_NAMES, *SCALAR_ARRAY_NAMES)
#: Exact per-slot digest recipe (W3 certification field, dict form).
DIGEST_RECIPE: Final[dict[str, Any]] = {
    "scope": ("13 contract arrays only (6 key + 5 event + 2 scalar); "
              "metadata excluded"),
    "framing": ("for name in sorted(names): sha256.update(name + b'\\x00' + "
                "str(dtype) + b'\\x00' + ','.join(shape) + b'\\x00' + "
                "array.tobytes()); hex digest"),
    "array_order": "lexicographic array name, dtype/shape framed",
    "hex": True,
}
KEY_BASIS_CHANNELS: Final[tuple[str, ...]] = (
    "breaking", "forming", "unchanged_covalent", "spatial_kappa",
    "critical_pair", "distance_weighted", "key_centroid")
SLOT_CONTRACT: Final[dict[str, Any]] = {
    "array_names": list(CONTRACT_ARRAY_NAMES),
    "basis_channels": list(KEY_BASIS_CHANNELS),
    "ch0_requires_u0": True,
    "K": "sorted(changed-bond atoms ∪ AND cv_spec.coordinates atoms)",
    "M": "changed-bond pairs, canonical key slots i<j",
    "event_sign_rule": "sign(B_tgt - B_src)",
    "event_delta_b_rule": "B_tgt - B_src per canonical pair",
    "event_offsets_rule": "r = x[node_j] - x[node_i] (Å)",
    "key_basis_rule": ("key_v channels 1..7 frozen Bridge math; channel 0 "
                       "(u0/a_ref) excluded, its projection mask stays false"),
    "key_basis_mask_rule": "channel norm > 1e-12",
    "g_atoms_decode": ("g_atoms is the per-curve ATOMIC-NUMBER payload "
                       "(Z fallback only); the K set is intent-derived"),
    # Fp/Fk/Fe hot-tensor layout (agreed with W1/W3, v61_eg11_hot_v1).
    "hot_layout": {
        "schema": "v61_eg11_hot_v1",
        "Fk": {
            "width": 9,
            "columns": ["norm_Ftilde", "key_v_ch1", "key_v_ch2", "key_v_ch3",
                        "key_v_ch4", "key_v_ch5", "key_v_ch6", "key_v_ch7",
                        "ch0_u0_placeholder"],
            "ch0_requires_u0": True, "ch0_value": "exact 0.0",
            "ch0_mask": False,
            "force_transform": ("F_tilde=(F/max(||F||,1e-12))*"
                                "arcsinh(||F||/s_F)"),
            "projections": "F_tilde . unit(key_v channels 1..7)",
        },
        "Fp": {"shape_per_event": "[1]",
               "formula": ("s*((F_i-F_j).unit(r_j-r_i))/2 on ORIGINAL force, "
                           "then asinh(v/s_Fp)")},
        "Fe": {"shape_per_position": "[1]",
               "formula": "asinh(sqrt(mean_env ||F||^2)/s_Fe)",
               "env": "atoms not in K", "empty_env_mask": False},
        "masks": ("mask-first then exact zero; a true physical zero keeps "
                  "mask=true; NaN/Inf forbidden"),
    },
}


class SlotShardError(RuntimeError):
    """Typed shard read/write refusal (``code`` is stable)."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = str(code)


def contract_digest(arrays: Mapping[str, np.ndarray]) -> str:
    """The exact per-slot digest (see :data:`DIGEST_RECIPE`)."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(b"\0")
        digest.update(",".join(str(int(v)) for v in array.shape).encode())
        digest.update(b"\0")
        digest.update(array.tobytes())
    return digest.hexdigest()


def normalize_contract(contract: Mapping[str, Any]) -> tuple[dict[str, Any],
                                                             dict[str, np.ndarray]]:
    """Split ``{13 arrays..., metadata}`` into (metadata, arrays) + digest."""
    arrays: dict[str, np.ndarray] = {}
    for name in CONTRACT_ARRAY_NAMES:
        if name not in contract:
            raise SlotShardError("SLOT_SHARD_ARRAY", f"missing array {name!r}")
        arrays[name] = np.asarray(contract[name])
    metadata = {
        "position": int(contract.get("position", -1)),
        "direction": str(contract.get("direction", "")),
        "curve_id": str(contract.get("curve_id", "")),
        "intent_id": str(contract.get("intent_id", "")),
        "label_status": str(contract.get("label_status", "")),
        "split": str(contract.get("split", "")),
        "slot_digest": str(contract.get("slot_digest")
                           or contract_digest(arrays)),
    }
    return metadata, arrays


def stack_contracts(metadata: Sequence[Mapping[str, Any]],
                    arrays: Sequence[Mapping[str, np.ndarray]]
                    ) -> dict[str, np.ndarray]:
    """Stack one shard's contracts into the shard npz layout."""
    n = len(arrays)
    key_offsets = np.zeros(n + 1, dtype=np.int64)
    event_offsets = np.zeros(n + 1, dtype=np.int64)
    key_parts: dict[str, list[np.ndarray]] = {name: [] for name in KEY_ARRAY_NAMES}
    event_parts: dict[str, list[np.ndarray]] = {
        name: [] for name in EVENT_ARRAY_NAMES}
    for index, array in enumerate(arrays):
        key_count = int(array["key_node_rows"].shape[0])
        event_count = int(array["event_pair_key_slots"].shape[0])
        key_offsets[index + 1] = key_offsets[index] + key_count
        event_offsets[index + 1] = event_offsets[index] + event_count
        for name in KEY_ARRAY_NAMES:
            value = np.asarray(array[name])
            key_parts[name].append(value.reshape((key_count,) + value.shape[1:]))
        for name in EVENT_ARRAY_NAMES:
            value = np.asarray(array[name])
            event_parts[name].append(
                value.reshape((event_count,) + value.shape[1:]))
    payload: dict[str, np.ndarray] = {
        "positions": np.asarray([m["position"] for m in metadata],
                                dtype=np.int64),
        "direction": np.asarray([DIRECTION_CODE.get(m["direction"], 0)
                                 for m in metadata], dtype=np.uint8),
        "slot_n_keys": np.asarray([a["slot_n_keys"] for a in arrays],
                                  dtype=np.int64).reshape(-1),
        "slot_n_events": np.asarray([a["slot_n_events"] for a in arrays],
                                    dtype=np.int64).reshape(-1),
        "key_offsets": key_offsets,
        "event_slot_offsets": event_offsets,
        "slot_digest": np.asarray([m["slot_digest"].encode("ascii")
                                   for m in metadata], dtype="S64"),
    }
    for name in KEY_ARRAY_NAMES:
        payload[name] = (np.concatenate(key_parts[name], axis=0)
                         if key_parts[name] else _empty_key(name))
    for name in EVENT_ARRAY_NAMES:
        payload[name] = (np.concatenate(event_parts[name], axis=0)
                         if event_parts[name] else _empty_event(name))
    return payload


def _empty_key(name: str) -> np.ndarray:
    tail = {"key_node_rows": (), "key_atomic_numbers": (),
            "key_positions": (3,), "key_basis": (7, 3),
            "key_basis_mask": (7,), "key_graph_index": ()}[name]
    dtype = np.bool_ if name == "key_basis_mask" else (
        np.float32 if name in ("key_positions", "key_basis") else np.int64)
    return np.zeros((0, *tail), dtype=dtype)


def _empty_event(name: str) -> np.ndarray:
    tail = {"event_pair_key_slots": (2,), "event_pair_node_rows": (2,),
            "event_sign": (), "event_delta_b": (),
            "event_offsets": (3,)}[name]
    dtype = np.float32 if name not in ("event_pair_key_slots",
                                       "event_pair_node_rows") else np.int64
    return np.zeros((0, *tail), dtype=dtype)


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes (shard / manifest identity)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "CODE_DIRECTION", "CONTRACT_ARRAY_NAMES", "DEFAULT_SHARD_SIZE",
    "DIGEST_RECIPE", "DIRECTION_CODE", "EVENT_ARRAY_NAMES", "KEY_ARRAY_NAMES",
    "KEY_BASIS_CHANNELS", "LEGACY_SCHEMA", "SCALAR_ARRAY_NAMES", "SHARD_SCHEMA",
    "SLOT_CONTRACT", "SlotShardError", "contract_digest", "normalize_contract",
    "sha256_file", "stack_contracts",
]
