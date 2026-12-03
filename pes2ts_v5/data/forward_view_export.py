"""Forward-view exporter for the V6.1 pool-50k cohort (torch-free numpy).

Builds the frozen F3 forward view per published pool position and writes a
SHARDED store the data zone can consume without importing ``pes2ts_v5``:
``forward_views_manifest.json`` + ``shard_<idx:06d>.npz`` per shard (frozen
arrays concatenated per record, offsets, positions, per-record digest).

The geometry math lives in :mod:`pes2ts_v5.data.forward_view_build`; this module
owns the CSV/parquet loaders, shard assembly and manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

from pes2ts_v5.data.forward_view_build import (
    FORWARD_VIEW_SCHEMA,
    ExportError,
    IntentRecord,
    _parse_atoms,
    _parse_bonds,
    _parse_cv,
    _parse_delta,
    build_frame,
)


def load_intents(path: str | Path, *, curves: set[str] | None = None
                 ) -> dict[tuple[str, str], IntentRecord]:
    """Parse ``reaction_intent.csv`` into ``{(curve_id, direction): record}``."""
    table: dict[tuple[str, str], IntentRecord] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            curve_id = str(row["curve_id"])
            if curves is not None and curve_id not in curves:
                continue
            direction = str(row["direction"])
            atoms = _parse_atoms(row.get("g_src", ""))
            if not atoms:
                atoms = _parse_atoms(row.get("g_tgt", ""))
            orders: dict[tuple[int, int], tuple[float, float]] = {}
            for i, j, order in _parse_bonds(row.get("g_src", "")):
                orders[(i, j)] = (order, 0.0)
            for i, j, order in _parse_bonds(row.get("g_tgt", "")):
                b_src = orders.get((i, j), (0.0, 0.0))[0]
                orders[(i, j)] = (b_src, order)
            delta_b = _parse_delta(row.get("delta_b_intent", ""))
            mismatch = [pair for pair, delta in delta_b.items()
                        if abs((orders.get(pair, (0.0, 0.0))[1]
                                - orders.get(pair, (0.0, 0.0))[0]) - delta)
                        > 1e-9]
            if mismatch:
                raise ExportError(
                    "EXPORT_DELTA_MISMATCH",
                    f"{curve_id}/{direction}: explicit delta_b_intent disagrees "
                    f"with G_tgt-G_src at {mismatch[:3]}")
            cv = _parse_cv(row.get("cv_spec", ""))
            table[(curve_id, direction)] = IntentRecord(
                curve_id=curve_id, direction=direction, atoms=atoms,
                orders=orders, delta_b=delta_b, cv_coordinates=cv)
    if not table:
        raise ExportError("EXPORT_NO_INTENTS", f"no intents parsed from {path}")
    return table


def load_curve_table(path: str | Path) -> dict[str, dict[str, Any]]:
    """``irc_curve.csv`` → per-curve structural row (n_nodes/ts/endpoints)."""
    table: dict[str, dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            table[str(row["curve_id"])] = {
                "n_nodes": int(row["n_nodes"]), "ts_index": int(row["ts_index"]),
                "endpoint_a": int(row["endpoint_a_index"]),
                "endpoint_b": int(row["endpoint_b_index"])}
    return table


def load_coords_offsets(path: str | Path) -> dict[str, dict[str, int]]:
    """``geom/curve_offsets.json`` → ``{curve_id: {offset, n_atoms, n_nodes}}``."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    curves = doc.get("curves", doc)
    return {str(cid): {"offset": int(entry["offset"]),
                       "n_atoms": int(entry["n_atoms"]),
                       "n_nodes": int(entry["n_nodes"])}
            for cid, entry in curves.items()}


def load_positions_map(path: str | Path, positions: np.ndarray
                       ) -> dict[int, tuple[str, int, str]]:
    """Crosswalk parquet → ``{global_frame_id: (curve_id, node_index, dir)}``."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - WSL/venv both ship it
        raise ExportError("EXPORT_NO_PARQUET", "pyarrow is required") from exc
    wanted = {int(p) for p in positions.tolist()}
    columns = ["global_frame_id", "curve_id", "canonical_node_index",
               "direction"]
    table = pq.read_table(str(path), columns=columns)
    frame_ids = table["global_frame_id"].to_numpy()
    curve_ids = table["curve_id"].to_pylist()
    node_ids = table["canonical_node_index"].to_numpy()
    directions = table["direction"].to_pylist()
    def _norm(direction: str) -> str:
        text = str(direction).strip().lower()
        if text in ("a", "a_fwd", "forward"):
            return "forward"
        if text in ("b", "b_rev", "reverse"):
            return "reverse"
        raise ExportError("EXPORT_DIRECTION",
                          f"unknown crosswalk direction {direction!r}")

    out: dict[int, tuple[str, int, str]] = {}
    for index, frame_id in enumerate(frame_ids):
        if int(frame_id) in wanted:
            out[int(frame_id)] = (str(curve_ids[index]), int(node_ids[index]),
                                  _norm(directions[index]))
    missing = wanted - set(out)
    if missing:
        raise ExportError(
            "EXPORT_CROSSWALK_MISSING",
            f"{len(missing)} positions have no crosswalk row, e.g. "
            f"{sorted(missing)[:5]}")
    return out



FORWARD_ARRAY_NAMES: Final[tuple[str, ...]] = (
    "z", "pos", "graph_index", "is_key", "degK", "intent_role",
    "edge_index", "edge_attr", "b_src", "b_tgt", "delta_b_intent",
    "abs_delta", "is_changed", "cv_target_delta", "signed_intent",
    "key_index", "pair_index")


def shard_frames(frames: Sequence[Mapping[str, np.ndarray]]
                 ) -> dict[str, np.ndarray]:
    """Concatenate one shard's frames into the frozen shard array layout."""
    if not frames:
        raise ExportError("EXPORT_EMPTY_SHARD", "no frames in shard")
    index_arrays: dict[str, list[np.ndarray]] = {
        "edge_index": [], "pair_index": []}
    out: dict[str, Any] = {
        name: [] for name in FORWARD_ARRAY_NAMES
        if name not in ("edge_index", "pair_index")}
    node_offsets = [0]
    edge_offsets = [0]
    key_offsets = [0]
    event_offsets = [0]
    for frame in frames:
        n_nodes = int(frame["z"].shape[0])
        n_edges = int(frame["edge_index"].shape[1])
        n_keys = int(frame["key_index"].shape[0])
        n_events = int(frame["pair_index"].shape[1])
        out["z"].append(frame["z"])
        out["pos"].append(frame["pos"])
        out["graph_index"].append(np.full(n_nodes, len(node_offsets) - 1,
                                          dtype=np.int64))
        out["is_key"].append(frame["is_key"])
        out["degK"].append(frame["degK"])
        out["intent_role"].append(frame["intent_role"])
        index_arrays["edge_index"].append(
            frame["edge_index"] + (node_offsets[-1] if n_edges else 0))
        out["edge_attr"].append(frame["edge_attr"])
        for name in ("b_src", "b_tgt", "delta_b_intent", "abs_delta",
                     "is_changed"):
            out[name].append(frame[name])
        out["cv_target_delta"].append(frame["cv_target_delta"])
        out["signed_intent"].append(frame["signed_intent"])
        out["key_index"].append(frame["key_index"] + node_offsets[-1])
        index_arrays["pair_index"].append(
            frame["pair_index"] + (node_offsets[-1] if n_events else 0))
        node_offsets.append(node_offsets[-1] + n_nodes)
        edge_offsets.append(edge_offsets[-1] + n_edges)
        key_offsets.append(key_offsets[-1] + n_keys)
        event_offsets.append(event_offsets[-1] + n_events)
    arrays: dict[str, np.ndarray] = {}
    for name in FORWARD_ARRAY_NAMES:
        if name in index_arrays:
            arrays[name] = (np.concatenate(index_arrays[name], axis=1)
                            if index_arrays[name]
                            else np.zeros((2, 0), dtype=np.int64))
            continue
        arrays[name] = np.concatenate(out[name], axis=0) if out[name] else \
            np.zeros((0,), dtype=np.float32)
    arrays["node_offsets"] = np.asarray(node_offsets, dtype=np.int64)
    arrays["edge_offsets"] = np.asarray(edge_offsets, dtype=np.int64)
    arrays["key_offsets"] = np.asarray(key_offsets, dtype=np.int64)
    arrays["event_offsets"] = np.asarray(event_offsets, dtype=np.int64)
    return arrays


def record_digest(frame: Mapping[str, np.ndarray]) -> bytes:
    """Per-record content digest over the frozen forward-view arrays."""
    digest = hashlib.sha256()
    for name in sorted(FORWARD_ARRAY_NAMES):
        array = np.ascontiguousarray(frame[name])
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(array.tobytes())
    return digest.digest()


def export_shards(*, positions: np.ndarray, positions_map: Mapping[int, tuple],
                  intents: Mapping[tuple[str, str], IntentRecord],
                  curve_table: Mapping[str, Mapping[str, Any]],
                  coords_path: str | Path,
                  coords_offsets: Mapping[str, Mapping[str, int]],
                  out_dir: str | Path, shard_size: int = 2048,
                  store_build_id: str = "",
                  source_sha256: Mapping[str, str] | None = None,
                  limit: int | None = None) -> dict[str, Any]:
    """Build and write the sharded forward-view store (returns the manifest)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    coords = np.load(str(coords_path), mmap_mode="r")
    wanted = np.asarray(positions, dtype=np.int64)
    if limit is not None:
        wanted = wanted[: int(limit)]
    shard_rows: list[dict[str, Any]] = []
    shard_index = 0
    for start in range(0, int(wanted.shape[0]), int(shard_size)):
        chunk = wanted[start:start + int(shard_size)]
        frames: list[dict[str, np.ndarray]] = []
        digests: list[bytes] = []
        for position in chunk.tolist():
            curve_id, node_index, direction = positions_map[int(position)]
            intent = intents.get((str(curve_id), str(direction)))
            if intent is None:
                raise ExportError(
                    "EXPORT_INTENT_MISSING",
                    f"position {position}: no intent for "
                    f"{(curve_id, direction)}")
            curve = coords_offsets[str(curve_id)]
            n_atoms = int(curve["n_atoms"])
            if not 0 <= int(node_index) < int(curve["n_nodes"]):
                raise ExportError(
                    "EXPORT_NODE_RANGE",
                    f"position {position}: node {node_index} outside "
                    f"0..{curve['n_nodes'] - 1}")
            base = int(curve["offset"]) + int(node_index) * n_atoms
            pos = np.asarray(coords[base:base + n_atoms], dtype=np.float64)
            frame = build_frame(intent, pos, n_atoms=n_atoms)
            frame["_position"] = np.asarray([position], dtype=np.int64)
            frames.append(frame)
            digests.append(record_digest(
                {name: frame[name] for name in FORWARD_ARRAY_NAMES}))
        arrays = shard_frames(frames)
        arrays["positions"] = chunk.astype(np.int64)
        arrays["record_sha256"] = np.frombuffer(
            b"".join(digests), dtype=np.uint8).reshape(-1, 32)
        name = f"shard_{shard_index:06d}.npz"
        path = out / name
        np.savez_compressed(path, **arrays)
        shard_rows.append({
            "shard": shard_index, "file": name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "n_positions": int(chunk.shape[0]),
            "position_first": int(chunk[0]), "position_last": int(chunk[-1])})
        shard_index += 1
        print(f"[forward_views] shard {shard_index} positions="
              f"{int(chunk.shape[0])} total={int(min(wanted.shape[0], (start + int(shard_size))))}",
              flush=True)
    manifest = {
        "schema": FORWARD_VIEW_SCHEMA,
        "matrix_id": "eg11", "store_build_id": str(store_build_id),
        "array_names": list(FORWARD_ARRAY_NAMES),
        "offset_names": ["node_offsets", "edge_offsets", "key_offsets",
                         "event_offsets"],
        "record_digest": "record_sha256 uint8[S,32]",
        "n_positions": int(wanted.shape[0]),
        "shards": shard_rows,
        "source_sha256": dict(source_sha256 or {}),
        "contract": {
            "K": "sorted(changed-bond atoms ∪ AND cv_spec.coordinates atoms)",
            "M": "changed-bond pairs, canonical key slots i<j",
            "event_sign": "sign(B_tgt - B_src)",
            "g_atoms": "curve atomic-number payload (Z); NOT the K set",
            "edge_attr": "17 packed slots frozen F3 superset",
        },
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    manifest_path = out / "forward_views_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    return manifest


__all__ = [
    "FORWARD_ARRAY_NAMES", "FORWARD_VIEW_SCHEMA", "ExportError",
    "IntentRecord", "build_frame", "export_shards", "load_coords_offsets",
    "load_curve_table", "load_intents", "load_positions_map", "record_digest",
    "shard_frames",
]
