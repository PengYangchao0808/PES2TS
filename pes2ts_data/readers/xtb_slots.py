"""Stage-2 slot intake + eg11 hot tensors for the xTB QC sidecar (torch-free).

Consumes the engine-zone slot publication (worker-2 contract
``pes2ts_v6_dual_decoder_slots_v1``: one ``pos_<idx>.npz`` per sampled position
plus ``slots_manifest.json``) and derives the MOVE hot tensors on a stage-1
:class:`~.xtb_features.FeatureStore`.  The array names below MIRROR the
engine-zone contract; this module never imports ``pes2ts_v5``.

* ``Fp = s * ((F_i - F_j) . unit(r_j - r_i)) / 2`` on the ORIGINAL force, then
  ``asinh(v / s_Fp)`` (project first, compress second).  ``r_j - r_i`` is the
  slot ``event_offsets``, ``s`` is ``event_sign``, i/j are canonical key slots
  i<j and the node rows come from ``event_pair_node_rows``.
* ``Fk = [||F_tilde||, F_tilde . unit(key_v[:, k])]`` with
  ``F_tilde = (F/max(||F||,eps)) * arcsinh(||F||/s_F)``: the norm-compressed
  force serves both the norm and the 7 basis channels 1..7.  Channel 0
  (``u0/a_ref``) needs the frozen encoder output and is EXCLUDED here (mask
  false; the model path fills it later), so the data-side hot width is 8.
* ``Fe = asinh(sqrt(mean_{j in env} dot(F_j,F_j)) / s_Fe)`` with
  ``env = atoms not in key_node_rows``.

Positions without slot coverage stay masked with exact zeros; NaN/Inf can never
reach an array.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ._common import ReaderError
from .xtb_features import (
    FeatureStore,
    assert_no_nan_inf,
    assign_inner_split,
    fit_equal_weight_scale,
    masked_zero,
    radial_compression,
)

__all__ = ["KEY_BASIS_CH0_REQUIRES_U0", "KEY_BASIS_CHANNELS", "NPZ_ARRAY_NAMES",
           "SLOT_SCHEMA", "SlotError", "build_hot_tensors", "load_slot_file",
           "load_slot_manifest", "slot_manifest_template", "write_slot_directory"]

SLOT_SCHEMA = "pes2ts_v6_dual_decoder_slots_v1"  # engine-zone contract (mirrored)
NPZ_ARRAY_NAMES = (
    "key_node_rows", "key_atomic_numbers", "key_positions", "event_pair_key_slots",
    "event_pair_node_rows", "event_sign", "event_delta_b", "event_offsets",
    "key_basis", "key_basis_mask", "key_graph_index", "slot_n_keys", "slot_n_events",
)
KEY_BASIS_CHANNELS = ("breaking", "forming", "unchanged_covalent", "spatial_kappa",
                      "critical_pair", "distance_weighted", "key_centroid")
KEY_BASIS_CH0_REQUIRES_U0 = True
_EPS = 1e-12


class SlotError(ReaderError):
    """Typed refusal for missing/mismatched slot publications."""


def load_slot_file(path: str | Path) -> dict[str, np.ndarray]:
    """Read one per-position slot ``.npz`` (strict array-name check)."""
    with np.load(str(path), allow_pickle=False) as payload:
        missing = [name for name in NPZ_ARRAY_NAMES if name not in payload.files]
        if missing:
            raise SlotError("SLOT_FILE", f"{path} is missing {missing}")
        arrays = {name: np.asarray(payload[name]) for name in NPZ_ARRAY_NAMES}
    k = int(np.asarray(arrays["slot_n_keys"]).reshape(-1)[0])
    m = int(np.asarray(arrays["slot_n_events"]).reshape(-1)[0])
    if arrays["key_node_rows"].shape != (k,) or arrays["key_basis"].shape != (k, 7, 3):
        raise SlotError("SLOT_SHAPE", f"{path}: K shapes inconsistent with slot_n_keys={k}")
    if arrays["event_pair_node_rows"].shape != (m, 2) or arrays["event_sign"].shape != (m,):
        raise SlotError("SLOT_SHAPE", f"{path}: event shapes inconsistent with slot_n_events={m}")
    return arrays


def load_slot_manifest(directory: str | Path) -> dict[str, Any]:
    """Load and validate a slot directory manifest (per-position rows)."""
    path = Path(directory) / "slots_manifest.json"
    if not path.exists():
        raise SlotError("SLOT_MANIFEST", f"no slots_manifest.json under {directory}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SLOT_SCHEMA:
        raise SlotError("SLOT_SCHEMA", f"unexpected slot schema {doc.get('schema')!r}")
    rows = list(doc.get("rows") or ())
    if not rows:
        raise SlotError("SLOT_EMPTY", "slots_manifest.json has no position rows")
    for row in rows:
        if "position" not in row or "file" not in row:
            raise SlotError("SLOT_ROW", f"slot manifest row lacks position/file: {row!r}")
    return doc


def write_slot_directory(directory: str | Path, contracts: Sequence[Mapping[str, Any]],
                         *, contract: Mapping[str, Any] | None = None) -> Path:
    """Write a slot directory in the engine-zone format (tests / CLI mirror)."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in contracts:
        position = int(entry["position"])
        arrays = {name: np.ascontiguousarray(entry["arrays"][name]) for name in NPZ_ARRAY_NAMES}
        name = f"pos_{position:012d}.npz"
        np.savez_compressed(root / name, **arrays)
        rows.append({"position": position, "file": name,
                     "curve_id": str(entry.get("curve_id", "")),
                     "intent_id": str(entry.get("intent_id", "")),
                     "direction": str(entry.get("direction", "")),
                     "split": str(entry.get("split", "")),
                     "n_keys": int(np.asarray(arrays["slot_n_keys"]).reshape(-1)[0]),
                     "n_events": int(np.asarray(arrays["slot_n_events"]).reshape(-1)[0])})
    body = {"schema": SLOT_SCHEMA, "array_names": list(NPZ_ARRAY_NAMES),
            "basis_channels": list(KEY_BASIS_CHANNELS),
            "ch0_requires_u0": KEY_BASIS_CH0_REQUIRES_U0,
            "rows": rows, "contract": dict(contract or {})}
    (root / "slots_manifest.json").write_text(json.dumps(body, indent=2, sort_keys=True),
                                              encoding="utf-8")
    return root


def slot_manifest_template(*, store_build_id: str, source: str, n_positions: int) -> dict[str, Any]:
    """Provenance skeleton for the engine-zone CLI ``contract`` field."""
    return {"store_build_id": store_build_id, "source": source, "n_positions": int(n_positions),
            "owner": "pes2ts_v5.data.dual_decoder_slots (torch-free engine-zone CLI)"}


def _inner_train_positions(store: FeatureStore, seed: int) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    crg = np.asarray(pq.read_table(store.root / "coverage.parquet", columns=["crg_id"])
                     .column("crg_id").to_pylist(), dtype=object)
    unique = sorted(set(crg.tolist()))
    train_crg, _ = assign_inner_split(unique, seed)
    train_set = set(np.asarray(unique, dtype=object)[train_crg].tolist())
    return np.array([c in train_set for c in crg], dtype=bool), crg


def build_hot_tensors(store: FeatureStore | str | Path, slots_dir: str | Path, seed: int = 17, *,
                      scales: Mapping[str, float] | None = None,
                      fit_scales: bool = True) -> dict[str, Any]:
    """Derive ``Fp``/``Fk``/``Fe`` hot tensors + masks for one seed."""
    st = store if isinstance(store, FeatureStore) else FeatureStore(store)
    manifest = load_slot_manifest(slots_dir)
    s = int(st.positions.size)
    force = np.asarray(st["force_ev_per_angstrom"], dtype=np.float64)
    force_valid = np.asarray(st["force_valid"], dtype=bool)
    atom_offsets = np.asarray(st["force_offsets"], dtype=np.int64)
    nat = np.diff(atom_offsets)

    rows = sorted(manifest["rows"], key=lambda r: int(r["position"]))
    slot_pos = np.asarray([int(r["position"]) for r in rows], dtype=np.int64)
    idx = np.searchsorted(st.positions, slot_pos)
    if np.any(idx >= s) or not np.array_equal(np.asarray(st.positions)[np.minimum(idx, s - 1)],
                                              slot_pos):
        raise SlotError("SLOT_POSITIONS", "slot position(s) absent from the feature store")
    if len(np.unique(slot_pos)) != slot_pos.size:
        raise SlotError("SLOT_DUPLICATE", "duplicate slot positions in manifest")
    if scales and "Fk_norm" in scales:
        s_f = float(scales["Fk_norm"])
        s_f_rec: dict[str, Any] = {"scale": s_f, "status": "given"}
    else:
        s_f_rec = dict(st.normalization(seed)["channels"]["Fk_norm"])
        s_f = float(s_f_rec["scale"])
    train_pos, crg = (_inner_train_positions(st, seed) if fit_scales else (None, None))

    key_counts = np.zeros(slot_pos.size, dtype=np.int64)
    ev_counts = np.zeros(slot_pos.size, dtype=np.int64)
    fp_raw: list[np.ndarray] = []
    fp_ok_list: list[np.ndarray] = []
    key_hot: list[np.ndarray] = []
    key_ok: list[np.ndarray] = []
    fe_raw = np.zeros(slot_pos.size, dtype=np.float64)
    fe_ok = np.zeros(slot_pos.size, dtype=bool)
    for j, row in enumerate(rows):
        arrays = load_slot_file(Path(slots_dir) / str(row["file"]))
        p = int(idx[j])
        k = int(np.asarray(arrays["slot_n_keys"]).reshape(-1)[0])
        m = int(np.asarray(arrays["slot_n_events"]).reshape(-1)[0])
        key_counts[j], ev_counts[j] = k, m
        off = int(atom_offsets[p])
        if k:
            node = np.asarray(arrays["key_node_rows"], dtype=np.int64)
            if node.size and (node.min() < 0 or node.max() >= int(nat[p])):
                raise SlotError("SLOT_KEY_NODE", f"position {int(slot_pos[j])}: key node out of frame")
            compressed = radial_compression(force[off + node], s_f).astype(np.float64)
            cnorm = np.linalg.norm(compressed, axis=-1, keepdims=True)
            basis = np.asarray(arrays["key_basis"], dtype=np.float64)
            bnorm = np.linalg.norm(basis, axis=-1)
            basis_ok = bnorm > _EPS
            unit = basis / np.maximum(bnorm[..., None], _EPS)
            proj = np.einsum("ik,ibk->ib", compressed, unit)
            hot = np.concatenate([cnorm, proj, np.zeros((k, 1), dtype=np.float64)],
                                 axis=-1).astype(np.float32)  # [K,9]: norm,ch1..7,ch0-placeholder
            hot_mask = np.concatenate(
                [np.ones((k, 1), dtype=bool),
                 np.asarray(arrays["key_basis_mask"], dtype=bool) & basis_ok,
                 np.zeros((k, 1), dtype=bool)], axis=-1)
            key_hot.append(hot)
            key_ok.append(hot_mask & bool(force_valid[p]))
        if m:
            pair_nodes = np.asarray(arrays["event_pair_node_rows"], dtype=np.int64)
            gi = off + pair_nodes[:, 0]
            gj = off + pair_nodes[:, 1]
            r = np.asarray(arrays["event_offsets"], dtype=np.float64)
            rnorm = np.linalg.norm(r, axis=-1)
            unit_bond = r / np.maximum(rnorm[..., None], _EPS)
            proj = np.einsum("ij,ij->i", force[gi] - force[gj], unit_bond) / 2.0
            vals = np.asarray(arrays["event_sign"], dtype=np.float64) * proj
            ok = (rnorm > _EPS) & bool(force_valid[p])
            fp_raw.append(vals)
            fp_ok_list.append(np.full(m, ok, dtype=bool))
        if nat[p] > k:
            keyed = np.zeros(int(nat[p]), dtype=bool)
            keyed[np.asarray(arrays["key_node_rows"], dtype=np.int64)] = True
            env = ~keyed
            frame_force = force[off:off + int(nat[p])]
            fe_raw[j] = np.sqrt(np.einsum("ij,ij->i", frame_force[env], frame_force[env]).mean())
            fe_ok[j] = bool(force_valid[p])

    fp_vals = np.concatenate(fp_raw) if fp_raw else np.zeros(0, dtype=np.float64)
    fp_all_ok = np.concatenate(fp_ok_list) if fp_ok_list else np.zeros(0, dtype=bool)
    if scales and "Fp" in scales:
        s_fp_rec = {"scale": float(scales["Fp"]), "status": "given"}
    elif fit_scales and fp_vals.size:
        row_of_event = idx[np.repeat(np.arange(slot_pos.size), ev_counts)]
        s_fp_rec = fit_equal_weight_scale(fp_vals, fp_all_ok & train_pos[row_of_event],
                                          crg[row_of_event])
    else:
        s_fp_rec = {"scale": 1.0, "status": "unfitted"}
    fp = masked_zero(np.arcsinh(fp_vals / float(s_fp_rec["scale"]))[:, None].astype(np.float32),
                     fp_all_ok)
    if scales and "Fe" in scales:
        s_fe_rec = {"scale": float(scales["Fe"]), "status": "given"}
    elif fit_scales and fe_ok.any():
        s_fe_rec = fit_equal_weight_scale(fe_raw, fe_ok & train_pos[idx], crg[idx])
    else:
        s_fe_rec = {"scale": 1.0, "status": "unfitted"}
    fe = np.zeros((s, 1), dtype=np.float32)
    fe[idx] = np.arcsinh(fe_raw / float(s_fe_rec["scale"]))[:, None].astype(np.float32)
    fe = masked_zero(fe, _scatter_bool(fe_ok, idx, s))
    mask_fp = _scatter_bool(_any_per_position(ev_counts, fp_all_ok), idx, s)
    mask_fe = _scatter_bool(fe_ok, idx, s)
    key_offsets = np.zeros(s + 1, dtype=np.int64)
    key_offsets[1:] = np.cumsum(_scatter_int(key_counts, idx, s))
    event_offsets = np.zeros(s + 1, dtype=np.int64)
    event_offsets[1:] = np.cumsum(_scatter_int(ev_counts, idx, s))
    hot = np.concatenate(key_hot) if key_hot else np.zeros((0, 8), dtype=np.float32)
    hot_ok = np.concatenate(key_ok) if key_ok else np.zeros((0, 8), dtype=bool)
    arrays = {
        "key_offsets": key_offsets, "event_offsets": event_offsets,
        "force_event": fp, "force_event_mask": np.asarray(fp_all_ok, dtype=bool),
        "force_key": hot, "force_key_mask": hot_ok, "force_env": fe,
        "mask_Fp": mask_fp,
        "mask_Fk": _scatter_bool(key_counts > 0, idx, s) & force_valid,
        "mask_Fe": mask_fe,
    }
    for name, arr in arrays.items():
        if np.asarray(arr).dtype.kind == "f":
            assert_no_nan_inf(np.asarray(arr), name)
    return {"arrays": arrays,
            "scales": {"Fk_norm": s_f, "Fk_norm_record": s_f_rec, "Fp": s_fp_rec, "Fe": s_fe_rec},
            "seed": int(seed), "n_positions": s, "slot_positions": int(slot_pos.size),
            "n_keys": int(key_counts.sum()), "n_events": int(ev_counts.sum()),
            "data_side_fk_width": 9,
            "fk_columns": "[0]=||F_tilde||, [1..7]=key_v channels 1..7 projections, "
                          "[8]=channel-0 (u0/a_ref) placeholder exact zero, mask=false",
            "ch0_requires_u0": KEY_BASIS_CH0_REQUIRES_U0,
            "coverage_flags": {"has_Fp": arrays["mask_Fp"], "has_Fk": arrays["mask_Fk"],
                               "has_Fe": arrays["mask_Fe"]}}


def _scatter_bool(values: np.ndarray, rows: np.ndarray, s: int) -> np.ndarray:
    out = np.zeros(s, dtype=bool)
    out[rows] = np.asarray(values, dtype=bool)
    return out


def _scatter_int(values: np.ndarray, rows: np.ndarray, s: int) -> np.ndarray:
    out = np.zeros(s, dtype=np.int64)
    out[rows] = np.asarray(values, dtype=np.int64)
    return out


def _any_per_position(counts: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Per slot-position: at least one valid event."""
    if ok.size == 0:
        return np.zeros(counts.size, dtype=bool)
    group = np.repeat(np.arange(counts.size), counts)
    good = np.bincount(group, weights=ok.astype(np.float64), minlength=counts.size)
    return (good > 0) & (counts > 0)
