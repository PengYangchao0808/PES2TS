"""Torch-free slot contract for the V6.1 dual-decoder QC sidecar.

This module is the authoritative, dependency-light slot contract for the
offline feature builder (W1 consumes the dumped ``.npz`` files; it must NOT
import ``pes2ts_v5`` at runtime).  The derivation math lives in
:mod:`pes2ts_v5.data.slot_basis` and is re-exported here.

Axis semantics (campaign code ``ae10c67``):

* **K** — ``sorted(changed-bond atoms ∪ CV-spec atoms)``.  A changed bond is an
  unordered pair whose bond order differs between ``G_src`` and ``G_tgt``; CV
  atoms come from ``cv_spec.coordinates``.  **``g_atoms`` is NOT the K set** —
  it is the per-curve ATOMIC-NUMBER payload (``G_src/G_tgt`` ``atoms`` key,
  fallback when ``irc_node`` has no ``atomic_numbers``).  The key set is always
  the intent-derived set.
* **M** — the same changed-bond pairs, canonical ``(i < j)`` in key-slot order;
  ``event_sign = sign(B_tgt − B_src)`` (breaking < 0, forming > 0).

``key_v`` channels 1–7 are emitted so ``Fk`` projects physical key forces on the
frozen basis; channel 0 is ``u0/a_ref`` (encoder output) and is explicitly
excluded — its projection mask must be false at data-build time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

from pes2ts_v5.data.slot_basis import (
    KEY_BASIS_CH0_REQUIRES_U0,
    KEY_BASIS_CHANNELS,
    SlotError,
    intent_key_rows,
    key_basis_channels,
)
from pes2ts_v5.data.slot_shards import (
    DEFAULT_SHARD_SIZE,
    SlotShardError,
    SlotShardStore,
    SlotShardWriter,
    contract_digest,
)

SLOT_SCHEMA: Final[str] = "pes2ts_v6_dual_decoder_slots_v1"
#: Writer/reader agreement: one ``.npz`` per sampled position.
NPZ_ARRAY_NAMES: Final[tuple[str, ...]] = (
    "key_node_rows",         # int64 [K] global node row per key atom
    "key_atomic_numbers",    # int64 [K] Z (g_atoms / irc_node atomic_numbers)
    "key_positions",         # float32 [K,3] current key coordinates (Å)
    "event_pair_key_slots",  # int64 [M,2] canonical key-slot pair (i<j)
    "event_pair_node_rows",  # int64 [M,2] same pair in global node rows
    "event_sign",            # float32 [M] sign(B_tgt - B_src)
    "event_delta_b",         # float32 [M] B_tgt - B_src
    "event_offsets",         # float32 [M,3] r = x[j] - x[i] (Å)
    "key_basis",             # float32 [K,7,3] key_v channels 1..7
    "key_basis_mask",        # bool [K,7] channel norm > 1e-12
    "key_graph_index",       # int64 [K] graph id (0 for single-frame)
    "slot_n_keys",           # int64 scalar
    "slot_n_events",         # int64 scalar
)


@dataclass(frozen=True)
class SlotContract:
    """One frame's slot arrays (see :data:`NPZ_ARRAY_NAMES`)."""

    arrays: Mapping[str, np.ndarray]
    curve_id: str = ""
    intent_id: str = ""
    direction: str = ""
    label_status: str = ""
    split: str = ""
    position: int = -1

    @property
    def n_keys(self) -> int:
        return int(self.arrays["slot_n_keys"])

    @property
    def n_events(self) -> int:
        return int(self.arrays["slot_n_events"])

    def slot_digest(self) -> str:
        """Canonical SHA-256 over every array (dtype/shape framed)."""
        digest = hashlib.sha256()
        for name in sorted(self.arrays):
            array = np.ascontiguousarray(self.arrays[name])
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(array.dtype).encode("utf-8"))
            digest.update(b"\0")
            digest.update(",".join(str(int(v)) for v in array.shape).encode())
            digest.update(b"\0")
            digest.update(array.tobytes())
        return digest.hexdigest()

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": SLOT_SCHEMA, "curve_id": self.curve_id,
            "intent_id": self.intent_id, "direction": self.direction,
            "label_status": self.label_status, "split": self.split,
            "position": int(self.position), "n_keys": self.n_keys,
            "n_events": self.n_events, "slot_digest": self.slot_digest(),
            "ch0_requires_u0": KEY_BASIS_CH0_REQUIRES_U0,
            "basis_channels": list(KEY_BASIS_CHANNELS)}


def derive_slots(frame: Mapping[str, Any], *, curve_id: str = "",
                 intent_id: str = "", direction: str = "",
                 label_status: str = "", split: str = "",
                 position: int = -1) -> SlotContract:
    """Derive the slot contract from one frame's arrays.

    Required arrays: ``pos``, ``edge_index``, ``edge_attr``,
    ``delta_b_intent``, ``abs_delta``, ``key_index`` and ``pair_index``.
    Optional: ``atomic_numbers`` (or ``z``) and ``graph_index``.
    """
    for key in ("pos", "edge_index", "edge_attr", "delta_b_intent",
                "abs_delta", "key_index", "pair_index"):
        if key not in frame:
            raise SlotError("SLOT_FRAME_KEY", f"frame is missing {key!r}")
    pos = np.asarray(frame["pos"], dtype=np.float64)
    key_rows = np.asarray(frame["key_index"], dtype=np.int64).reshape(-1)
    if key_rows.size == 0:
        raise SlotError("SLOT_KEY_SET_EMPTY", "frame key_index is empty")
    pair_index = np.asarray(frame["pair_index"], dtype=np.int64)
    if pair_index.ndim != 2 or int(pair_index.shape[0]) != 2:
        raise SlotError("SLOT_PAIR_INDEX",
                        f"pair_index must be [2,M], got {list(pair_index.shape)}")
    node_to_slot = {int(node): slot for slot, node in enumerate(key_rows)}
    pair_slots = np.zeros((int(pair_index.shape[1]), 2), dtype=np.int64)
    for m in range(int(pair_index.shape[1])):
        try:
            slot_a = node_to_slot[int(pair_index[0, m])]
            slot_b = node_to_slot[int(pair_index[1, m])]
        except KeyError as exc:
            raise SlotError("SLOT_PAIR_NOT_KEY",
                            f"pair_index row is not a key atom: {exc}") from exc
        pair_slots[m] = ((slot_a, slot_b) if slot_a <= slot_b
                         else (slot_b, slot_a))
    delta_ref = frame.get("event_delta_b", frame.get("pair_edit"))
    delta_ref = frame.get("event_delta_b", frame.get("pair_edit"))
    if delta_ref is None:
        delta_ref = _pair_events_from_forward_view(frame, pair_slots)
    if delta_ref is None:
        raise SlotError(
            "SLOT_EVENT_DELTA",
            "frame must supply event_delta_b / pair_edit [M] (or a forward "
            "view with delta_b_intent/is_changed) so the event sign is the "
            "intent sign sign(B_tgt - B_src); the pair order alone is "
            "canonical and carries no sign")
    event_delta_b = np.asarray(delta_ref, dtype=np.float64).reshape(-1)
    if int(event_delta_b.shape[0]) != int(pair_slots.shape[0]):
        raise SlotError(
            "SLOT_EVENT_DELTA",
            f"event_delta_b has {int(event_delta_b.shape[0])} rows for "
            f"{int(pair_slots.shape[0])} pairs")
    sign = np.sign(event_delta_b)
    atomic = frame.get("atomic_numbers", frame.get("z"))
    if atomic is not None:
        atomic = np.asarray(atomic, dtype=np.int64).reshape(-1)
        if int(atomic.shape[0]) < int(key_rows.max()) + 1:
            raise SlotError("SLOT_ATOMIC_NUMBERS",
                            "atomic numbers do not cover the key rows")
        key_atomic = atomic[key_rows]
    else:
        key_atomic = np.zeros(key_rows.shape[0], dtype=np.int64)
    key_pos = pos[key_rows]
    offsets = (key_pos[pair_slots[:, 1]] - key_pos[pair_slots[:, 0]]
               if int(pair_slots.shape[0]) else np.zeros((0, 3)))
    basis, basis_mask = key_basis_channels(
        pos, key_rows, frame["edge_index"], frame["edge_attr"],
        frame["delta_b_intent"], frame["abs_delta"], pair_slots)
    graph_index = np.asarray(
        frame.get("graph_index",
                  np.zeros(int(pos.shape[0]), dtype=np.int64)), dtype=np.int64)
    arrays = {
        "key_node_rows": key_rows.astype(np.int64),
        "key_atomic_numbers": key_atomic.astype(np.int64),
        "key_positions": key_pos.astype(np.float32),
        "event_pair_key_slots": pair_slots.astype(np.int64),
        "event_pair_node_rows": key_rows[pair_slots].astype(np.int64),
        "event_sign": sign.astype(np.float32),
        "event_delta_b": event_delta_b.astype(np.float32),
        "event_offsets": offsets.astype(np.float32),
        "key_basis": basis,
        "key_basis_mask": basis_mask,
        "key_graph_index": graph_index[key_rows].astype(np.int64),
        "slot_n_keys": np.asarray(key_rows.shape[0], dtype=np.int64),
        "slot_n_events": np.asarray(pair_slots.shape[0], dtype=np.int64),
    }
    return SlotContract(arrays=arrays, curve_id=str(curve_id),
                        intent_id=str(intent_id), direction=str(direction),
                        label_status=str(label_status), split=str(split),
                        position=int(position))


def _pair_events_from_forward_view(frame: Mapping[str, Any],
                                   pair_slots: np.ndarray) -> np.ndarray | None:
    """ΔB per pair from the forward view's directed edge scalars (frozen sign).

    Looks up the directed edge carrying ``delta_b_intent`` for each canonical
    pair; the intent sign is that ΔB (the pair order is canonical i<j and
    carries no sign).  Returns ``None`` when the forward scalars are absent.
    """
    if ("delta_b_intent" not in frame or "is_changed" not in frame
            or "edge_index" not in frame or "key_index" not in frame):
        return None
    key_rows = np.asarray(frame["key_index"], dtype=np.int64).reshape(-1)
    edge_index = np.asarray(frame["edge_index"], dtype=np.int64)
    delta = np.asarray(frame["delta_b_intent"], dtype=np.float64).reshape(-1)
    changed = np.asarray(frame["is_changed"], dtype=np.float64).reshape(-1) > 0
    node_to_slot = {int(node): slot for slot, node in enumerate(key_rows)}
    lookup: dict[tuple[int, int], float] = {}
    for edge in range(int(edge_index.shape[1])):
        if not changed[edge]:
            continue
        src, dst = int(edge_index[0, edge]), int(edge_index[1, edge])
        if src not in node_to_slot or dst not in node_to_slot:
            continue
        a, b = node_to_slot[src], node_to_slot[dst]
        pair = (a, b) if a < b else (b, a)
        lookup.setdefault(pair, float(delta[edge]))
    out = np.zeros(int(pair_slots.shape[0]), dtype=np.float64)
    for row in range(int(pair_slots.shape[0])):
        pair = (int(pair_slots[row, 0]), int(pair_slots[row, 1]))
        if pair not in lookup:
            raise SlotError(
                "SLOT_EVENT_DELTA",
                f"pair {pair} has no changed directed edge carrying "
                "delta_b_intent in the forward view")
        out[row] = lookup[pair]
    return out


def write_slots(directory: str | Path, contract: SlotContract) -> dict[str, Any]:
    """Write one position's ``.npz`` + return its manifest row."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    name = f"pos_{int(contract.position):012d}.npz"
    path = target / name
    np.savez_compressed(path, **{k: contract.arrays[k]
                                 for k in NPZ_ARRAY_NAMES})
    row = contract.metadata()
    row.update({"file": name,
                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return row


def read_slots(path: str | Path, *, verify: bool = True):
    """Read a slot store: single npz → dict, sharded/legacy dir → store object.

    The sharded format is :mod:`pes2ts_v5.data.slot_shards`
    (``v61_slot_shards_v1``, ~10k positions per uncompressed npz shard, atomic
    writes, per-shard SHA + per-slot digest checks).  A legacy per-position
    directory is still readable through the migration fallback.
    """
    from pes2ts_v5.data.slot_shards import read_slots as _read

    return _read(path, verify=verify)


def write_manifest(directory: str | Path, rows: Sequence[Mapping[str, Any]],
                   *, contract: Mapping[str, Any] | None = None) -> Path:
    """Write ``slots_manifest.json`` (per-position rows + schema + digest)."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    body = {
        "schema": SLOT_SCHEMA,
        "array_names": list(NPZ_ARRAY_NAMES),
        "basis_channels": list(KEY_BASIS_CHANNELS),
        "ch0_requires_u0": KEY_BASIS_CH0_REQUIRES_U0,
        "rows": [dict(row) for row in rows],
        "contract": dict(contract or {}),
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode("utf-8")
    body["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    path = target / "slots_manifest.json"
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")
    return path


__all__ = [
    "DEFAULT_SHARD_SIZE", "SlotShardError", "SlotShardStore",
    "SlotShardWriter", "contract_digest", "KEY_BASIS_CH0_REQUIRES_U0", "KEY_BASIS_CHANNELS", "NPZ_ARRAY_NAMES",
    "SLOT_SCHEMA", "SlotContract", "SlotError", "derive_slots",
    "intent_key_rows", "key_basis_channels", "read_slots", "write_manifest",
    "write_slots",
]
