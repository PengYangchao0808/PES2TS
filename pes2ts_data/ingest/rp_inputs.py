"""V7.0 RP-RL frozen per-reaction run inputs -- BUILDER (WSL side; numpy + pyarrow only).

``build_rp_inputs`` (loader: :mod:`pes2ts_data.readers.rp_inputs`) freezes, per
curve of the 5K pilot cohort: atomic numbers + frozen atom order (idx_v2
``curves.json``), the REACTANT-side start geometry (float64 geometry pack, frame
of the start node; ``start_semantics="x0"`` = curve start = reactant end), the
changed-bond edits ``[[i, j, delta_b, b_src, b_tgt], ...]`` + active core + CV
pairs (forward-view store) and charge/multiplicity from idx_v2 metadata (absent
for this delivery -> ``null`` + reason, or an *explicitly recorded* assumption;
nothing is invented).  Unresolvable curves are listed in ``manifest["skipped"]``
with a reason (``empty_core``, ``reactant_endpoint_unresolved``, ...), never
dropped silently.

Curve layout (verified on the frozen store): node ``endpoint_a`` (0) is the
reactant end, ``ts_index`` the TS, ``endpoint_b`` the product end; R/P comes from
``curve_quality.csv`` (``endpoint_sides``).  Forward-view branches run TS ->
product carrying the intent of *their own* side (code 1 ``forward`` on
``ts_index..endpoint_b``, code 2 ``reverse`` on ``endpoint_a..ts_index-1``), so
the reactant -> product intent is the one stored on the opposite branch; it is
cross-checked against the edit geometry.  The coverage ``x0_global_frame_id`` is
the V6.1 TS-side x0 (recorded for reference only, not the reactant).
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
import pyarrow.parquet as pq

from pes2ts_core.evaluation.irc_curve import atom_order_sha256
from pes2ts_core.utils.hashing import sha256_file
from pes2ts_data.readers.idx_v2 import IdxV2Reader
from pes2ts_data.readers.rp_inputs import SCHEMA, SEALED_ROLES, edits_sha256

__all__ = ["FORWARD_DIR", "MEMMAP_DIR", "COVERAGE_PARQUET", "build_rp_inputs"]

_CACHE = Path(os.environ.get("PES2TS_RP_INPUTS_ROOT", "/pes2ts_datastore/03_feature_cache"))
FORWARD_DIR: Final[Path] = _CACHE / "v61_eg11_pool50k_frame_v1/forward_views"
MEMMAP_DIR: Final[Path] = FORWARD_DIR.parent / "forward_views_memmap"
COVERAGE_PARQUET: Final[Path] = _CACHE / "v61_eg11_pool50k_eg11_v2/coverage.parquet"
#: forward-view direction codes -> reaction_intent.csv direction names
DIRECTION_NAMES: Final[dict[int, str]] = {1: "forward", 2: "reverse"}
#: start-node choice: ``x0``/``reactant`` -> reactant end, ``product`` -> product end
_START_SIDE: Final[dict[str, str]] = {"x0": "R", "reactant": "R", "product": "P"}
_FV_ARRAYS: Final[tuple[str, ...]] = ("positions", "direction", "node_offsets", "edge_offsets", "event_offsets", "z", "pos", "edge_index", "b_src", "b_tgt", "delta_b_intent", "cv_target_delta", "pair_index")
_STR_FIELDS: Final[tuple[str, ...]] = ("curve_id", "role", "direction", "start_branch_direction", "atom_order_sha256", "edits_sha256", "charge_multiplicity_reason")
_NO_CHARGE: Final[str] = "idx_v2_curve_metadata_has_no_charge_multiplicity"


class _ForwardStore:
    """Read-only memmap view of the forward-view store (per-frame slices)."""

    def __init__(self, directory: str | Path) -> None:
        self.arrays = {n: np.load(Path(directory) / f"{n}.npy", mmap_mode="r") for n in _FV_ARRAYS}

    def frame(self, position: int) -> dict[str, Any] | None:
        a = self.arrays
        i = int(np.searchsorted(a["positions"], position))
        if i >= a["positions"].size or int(a["positions"][i]) != position:
            return None
        n0, n1 = int(a["node_offsets"][i]), int(a["node_offsets"][i + 1])
        e0, e1 = int(a["edge_offsets"][i]), int(a["edge_offsets"][i + 1])
        v0, v1 = int(a["event_offsets"][i]), int(a["event_offsets"][i + 1])
        pairs: dict[tuple[int, int], tuple[float, float, float]] = {}
        for u, v, s, t, d in zip(a["edge_index"][0, e0:e1] - n0, a["edge_index"][1, e0:e1] - n0,
                                 a["b_src"][e0:e1], a["b_tgt"][e0:e1], a["delta_b_intent"][e0:e1]):
            pairs[(min(u, v), max(u, v))] = (float(s), float(t), float(d))
        changed = sorted(k for k, v in pairs.items() if v[2] != 0.0)
        cv = np.asarray(a["cv_target_delta"][i])
        return {
            "direction_code": int(a["direction"][i]), "z": np.asarray(a["z"][n0:n1], dtype=np.int64),
            "pos": np.asarray(a["pos"][n0:n1], dtype=np.float64),
            "edits": [[k[0], k[1], pairs[k][2], pairs[k][0], pairs[k][1]] for k in changed],
            "orders": {k: (v[0], v[1]) for k, v in pairs.items() if v[0] > 0.0 or v[1] > 0.0},
            "pair_index": {(min(u, v), max(u, v)) for u, v in (a["pair_index"][:, v0:v1] - n0).T.tolist()},
            "cv": tuple((k, float(cv[n])) for n, k in enumerate(changed[:cv.size]) if cv[n] != 0.0),
        }


class _GeometryPack:
    """``<dataset>/geom`` float64 pack: ``curves[cid] = {n_atoms, n_nodes, offset}``."""

    def __init__(self, directory: str | Path) -> None:
        doc = json.loads((Path(directory) / "curve_offsets.json").read_text(encoding="utf-8"))
        if doc.get("schema") != "v53mp_geom_pack_v1":
            raise ValueError(f"GEOM_SCHEMA: {doc.get('schema')!r}")
        self.binding, self.curves = doc["binding"], doc["curves"]
        self.coords = np.load(Path(directory) / "coords.f64.npy", mmap_mode="r")

    def node(self, curve_id: str, node_index: int) -> np.ndarray:
        c = self.curves[curve_id]
        lo = int(c["offset"]) + node_index * int(c["n_atoms"])
        return np.asarray(self.coords[lo:lo + int(c["n_atoms"])], dtype=np.float64)


def _dataset_root(idx_root: Path) -> Path:
    """idx_v2 root when it carries the tables, else its parent (``v53mp_50k_data``)."""
    return idx_root if (idx_root / "curve_quality.csv").is_file() else idx_root.parent


def _quality_table(path: Path, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["curve_id"] in ids:
                    note = json.loads(row.get("note") or "{}")
                    out[row["curve_id"]] = {"endpoint_sides": note.get("endpoint_sides"),
                                            "g1_orientation": note.get("orientation", {}).get("g1_orientation")}
    return out


def _coverage(path: Path, ids: Sequence[str]) -> dict[str, tuple[str, int]]:
    """curve_id -> (crg_id, coverage ``x0_global_frame_id`` of the lowest position)."""
    t = pq.read_table(path, columns=["position", "curve_id", "crg_id", "x0_global_frame_id"])
    curve = np.asarray(t["curve_id"].to_pylist(), dtype=object)
    crg = t["crg_id"].to_pylist()
    pos, x0 = (t[c].to_numpy() for c in ("position", "x0_global_frame_id"))
    out: dict[str, tuple[str, int]] = {}
    for c in ids:
        rows = np.flatnonzero(curve == c)
        if rows.size:
            first = int(rows[np.argmin(pos[rows])])
            out[c] = (str(crg[first]), int(x0[first]))
    return out


def _roles(inner_split: Any) -> dict[str, str]:
    roles = inner_split.roles if hasattr(inner_split, "roles") else inner_split
    if not isinstance(roles, Mapping) or any(r in SEALED_ROLES for r in roles):
        raise ValueError(f"SEALED_CONFIRM: inner_split roles {list(roles)} are not RP inputs")
    return {str(c): str(role) for role, ids in roles.items() for c in ids}


def _reactant_node(curve_id: str, quality: Mapping[str, Any], meta: Mapping[str, Any],
                   semantics: str) -> int | None:
    sides = quality.get("endpoint_sides") or {}
    ends = [k for k, v in sides.items() if v == _START_SIDE[semantics]]
    if len(ends) != 1 or len(set(sides.values())) != 2:
        return None
    return int(meta["endpoint_a" if ends[0] == "endpoint_0" else "endpoint_b"])


def _edit_contrast(xyz: np.ndarray, edits: Sequence[Sequence[float]]) -> float:
    """mean distance of forming pairs minus mean distance of breaking pairs (Å)."""
    forming = [np.linalg.norm(xyz[e[0]] - xyz[e[1]]) for e in edits if e[2] > 0]
    breaking = [np.linalg.norm(xyz[e[0]] - xyz[e[1]]) for e in edits if e[2] < 0]
    return float(np.mean(forming) - np.mean(breaking)) if forming and breaking else 0.0


def _resolve(cid: str, role: str, index: Mapping[str, int], frame0: np.ndarray, idx: IdxV2Reader,
             store: _ForwardStore, geom: _GeometryPack, quality: Mapping[str, Any],
             coverage: Mapping[str, tuple[str, int]], semantics: str,
             assumed: tuple[int, int] | None) -> dict[str, Any]:
    """Resolve one curve into a manifest row; ``reason`` marks a skip."""
    row: dict[str, Any] = {"curve_id": cid, "reaction_id": cid, "role": role,
                           "crg_id": coverage.get(cid, ("", -1))[0]}
    if cid not in index or cid not in geom.curves:
        return {**row, "reason": "curve_not_in_idx_v2"}
    meta = idx.curve_meta(index[cid])
    z = [int(v) for v in meta["atomic_numbers"]]
    node = _reactant_node(cid, quality, meta, semantics)
    if node is None:
        return {**row, "reason": "reactant_endpoint_unresolved"}
    position = int(frame0[index[cid]]) + node
    row.update(start_position=position, start_node_index=node,
               x0_frame_id=coverage.get(cid, ("", -1))[1])
    frame = store.frame(position)
    if frame is None or frame["z"].tolist() != z:
        return {**row, "reason": "start_frame_missing" if frame is None else "atom_order_mismatch"}
    xyz = geom.node(cid, node)
    if xyz.shape != (len(z), 3) or not np.all(np.isfinite(xyz)):
        return {**row, "reason": "start_geometry_invalid"}
    pos_diff = float(np.max(np.abs(xyz - frame["pos"])))
    if pos_diff > 0.01:
        return {**row, "reason": "geometry_source_mismatch", "max_abs_diff_a": pos_diff}
    # Forward-view branches run TS -> product carrying the intent of *their* side, so the
    # reactant->product intent is the one stored on the opposite branch.
    other = int(meta["endpoint_b"] if node == meta["endpoint_a"] else meta["endpoint_a"])
    ts = int(meta["ts_index"])
    intent = _opposite_branch(store, int(frame0[index[cid]]), frame["direction_code"], other, ts, z)
    if intent is None:
        return {**row, "reason": "intent_frame_missing"}
    if not intent["edits"]:
        return {**row, "reason": "empty_core"}
    if intent["pair_index"] != {tuple(e[:2]) for e in intent["edits"]}:
        return {**row, "reason": "pair_index_mismatch"}
    # Edit-direction check: the reactant end must be the g_src side of the intent, i.e. its
    # forming-minus-breaking distance contrast must exceed the one at the product end.
    contrast = _edit_contrast(xyz, intent["edits"]) - _edit_contrast(geom.node(cid, other), intent["edits"])
    if not contrast > 0.0:
        return {**row, "reason": "start_edit_inconsistent"}
    charge, mult = meta.get("charge"), meta.get("multiplicity")
    is_assumed = (charge is None or mult is None) and assumed is not None
    if is_assumed:
        charge, mult = assumed
    active = sorted({int(a) for e in intent["edits"] for a in e[:2]})
    row.update(
        direction=DIRECTION_NAMES.get(intent["direction_code"], str(intent["direction_code"])),
        start_branch_direction=DIRECTION_NAMES.get(frame["direction_code"], str(frame["direction_code"])),
        intent_frame_position=intent["position"],
        n_atoms=len(z), n_active=len(active), n_edits=len(intent["edits"]), ts_index=ts,
        atom_order_sha256=atom_order_sha256(tuple(z)), edits_sha256=edits_sha256(intent["edits"]),
        charge=None if charge is None else int(charge), multiplicity=None if mult is None else int(mult),
        charge_multiplicity_assumed=bool(is_assumed),
        charge_multiplicity_reason=None if charge is not None and mult is not None else _NO_CHARGE,
        reactant_evidence=f"curve_quality.endpoint_sides[endpoint_{0 if node == meta['endpoint_a'] else 1}]",
        g1_orientation=quality.get("g1_orientation"), fv_pos_max_abs_diff_a=pos_diff,
        edit_contrast_a=round(contrast, 4),
        _z=z, _xyz=xyz, _active=active, _edits=intent["edits"], _orders=intent["orders"], _cv=intent["cv"])
    return row


def _opposite_branch(store: _ForwardStore, frame0: int, start_code: int, other: int, ts: int,
                     z: list[int]) -> dict[str, Any] | None:
    """First stored frame walking from the opposite end towards the TS whose direction differs."""
    step = 1 if other < ts else -1
    for node in range(other, ts + step, step):
        frame = store.frame(frame0 + node)
        if frame is not None and frame["direction_code"] != start_code and frame["z"].tolist() == z:
            return {**frame, "position": frame0 + node}
    return None


def _ragged(row: Mapping[str, Any], key: str) -> list[Any]:
    """Row field -> rectangular list; ``orders``/``cv`` are pair-keyed mappings."""
    if key == "orders":
        return [[i, j, s, t] for (i, j), (s, t) in sorted(row["_orders"].items())]
    if key == "cv":
        return [[i, j, d] for (i, j), d in row["_cv"]]
    return list(row["_" + key])


def _write_npz(out_dir: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Flatten ragged per-curve arrays into pickle-free arrays + offsets; return sha256."""
    payload: dict[str, np.ndarray] = {"schema": np.asarray(SCHEMA)}
    for key, width, dtype in (("z", 1, np.int64), ("xyz", 3, np.float64), ("active", 1, np.int64), ("edits", 5, np.float64), ("orders", 4, np.float64), ("cv", 3, np.float64)):
        chunks = [np.asarray(_ragged(r, key), dtype=dtype).reshape(-1, width) for r in rows]
        payload["_" + key] = np.concatenate(chunks) if chunks else np.zeros((0, width), dtype=dtype)
        payload["_" + key + "_offsets"] = np.cumsum([0] + [len(c) for c in chunks]).astype(np.int64)
    for name in _STR_FIELDS:
        payload[name] = np.asarray([r.get(name) or "" for r in rows], dtype=str)
    for name in ("charge", "multiplicity"):
        payload[name] = np.asarray([-1 if r[name] is None else r[name] for r in rows], dtype=np.int64)
        payload["has_" + name] = np.asarray([r[name] is not None for r in rows], dtype=bool)
    payload["charge_assumed"] = np.asarray([bool(r.get("charge_multiplicity_assumed")) for r in rows], dtype=bool)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "inputs.npz"
    np.savez_compressed(path, **payload)
    return sha256_file(path)


def _git_commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_rp_inputs(cohort_ids: Sequence[str], inner_split: Any, *, out_dir: str | Path,
                    start_semantics: str = "x0", idx_root: str | Path | None = None,
                    memmap_dir: str | Path | None = None, coverage_parquet: str | Path | None = None,
                    geom_dir: str | Path | None = None, quality_csv: str | Path | None = None,
                    assume_charge_multiplicity: tuple[int, int] | None = None) -> dict[str, Any]:
    """Freeze per-reaction RP start inputs for ``cohort_ids`` (both roles).

    ``inner_split`` exposes ``{role: [curve_id, ...]}`` (``InnerSplit.roles``).
    ``assume_charge_multiplicity=(q, m)`` fills curves whose idx_v2 metadata
    lacks charge/multiplicity with an *explicitly recorded* assumption
    (``charge_multiplicity_assumed=True``; manifest ``charge_multiplicity_source``).
    Writes ``<out_dir>/inputs.npz`` + ``<out_dir>/manifest.json`` (schema
    ``pes2ts_rp_inputs_v1``) and returns the manifest.
    """
    if start_semantics not in _START_SIDE:
        raise ValueError(f"START_SEMANTICS: {start_semantics!r} not in {sorted(_START_SIDE)}")
    if not cohort_ids or len(set(cohort_ids)) != len(cohort_ids):
        raise ValueError("COHORT_EMPTY/COHORT_DUPLICATE: need unique non-empty cohort_ids")
    role_of = _roles(inner_split)
    idx = IdxV2Reader(idx_root)
    root = _dataset_root(idx.root)
    geom_dir, memmap_dir = Path(geom_dir or root / "geom"), Path(memmap_dir or MEMMAP_DIR)
    quality_csv = Path(quality_csv or root / "curve_quality.csv")
    coverage_parquet = Path(coverage_parquet or COVERAGE_PARQUET)
    store, geom = _ForwardStore(memmap_dir), _GeometryPack(geom_dir)
    quality = _quality_table(quality_csv, cohort_ids)
    coverage = _coverage(coverage_parquet, cohort_ids) if coverage_parquet.is_file() else {}
    index = {c: i for i, c in enumerate(idx.curve_ids)}
    n_nodes = np.asarray([int(m["n_nodes"]) for m in idx.curves], dtype=np.int64)
    frame0 = np.concatenate([[0], np.cumsum(n_nodes)[:-1]])
    rows, skipped = [], []
    for cid in cohort_ids:
        row = _resolve(cid, role_of.get(cid, "unassigned"), index, frame0, idx, store, geom,
                       quality.get(cid, {}), coverage, start_semantics, assume_charge_multiplicity)
        (rows if "reason" not in row else skipped).append(row)
    inputs_sha = _write_npz(Path(out_dir), rows)
    reasons = sorted({s["reason"] for s in skipped})
    n_assumed = sum(bool(x["charge_multiplicity_assumed"]) for x in rows)
    source = ("assumed_neutral_singlet" if n_assumed == len(rows) and rows
              else "idx_v2_curve_metadata" if not n_assumed else "mixed")
    sha = lambda p: sha256_file(p) if Path(p).is_file() else None  # noqa: E731
    manifest: dict[str, Any] = {
        "schema": SCHEMA, "start_semantics": start_semantics,
        "charge_multiplicity_source": source,
        "charge_multiplicity_assumption": {"charge": assume_charge_multiplicity[0],
                                           "multiplicity": assume_charge_multiplicity[1],
                                           "n_curves": n_assumed} if assume_charge_multiplicity else None,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "code_commit": _git_commit(Path(__file__).resolve().parents[2]), "inputs_sha256": inputs_sha,
        "counts": {"cohort": len(cohort_ids), "resolved": len(rows), "skipped": len(skipped),
                   "by_role": {r: sum(x["role"] == r for x in rows) for r in sorted(set(role_of.values()))},
                   "skip_reasons": {r: sum(s["reason"] == r for s in skipped) for r in reasons},
                   "charge_available": sum(x["charge"] is not None for x in rows),
                   "multiplicity_available": sum(x["multiplicity"] is not None for x in rows),
                   "charge_multiplicity_assumed": n_assumed},
        "n_active_stats": _stats([x["n_active"] for x in rows]),
        "notes": ["x0_frame_id is the coverage table's V6.1 TS-side x0 (-1 = near-TS replica), not the reactant",
                  "charge/multiplicity come from idx_v2 curve metadata; when absent: null + reason, unless the "
                  "builder was given an explicit assumption (charge_multiplicity_assumed=True, "
                  "charge_multiplicity_source=assumed_neutral_singlet) -- never silently",
                  "edits_sha256 == reaction_graph_ref; edits are [[i,j,delta_b,b_src,b_tgt]] in frozen atom order",
                  "direction: forward-view code 1 -> 'forward' (reaction_intent.csv), 2 -> 'reverse'"],
        "sources": {"idx_v2_curves_json": str(idx.root / "curves.json"),
                    "idx_v2_curves_sha256": sha(idx.root / "curves.json"),
                    "idx_v2_dataset_hash": idx.dataset_hash, "forward_memmap_dir": str(memmap_dir),
                    "forward_memmap_manifest_sha256": sha(memmap_dir / "forward_memmap_manifest.json"),
                    "forward_shards_manifest_sha256": sha(FORWARD_DIR / "forward_shards_manifest.json"),
                    "coverage_parquet": str(coverage_parquet), "coverage_parquet_sha256": sha(coverage_parquet),
                    "curve_quality_csv_sha256": sha(quality_csv), "geom_dir": str(geom_dir),
                    "geom_curve_offsets_sha256": sha(geom_dir / "curve_offsets.json"),
                    "geom_coords_sha256": geom.binding.get("coords_sha256")},
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows], "skipped": skipped,
    }
    (Path(out_dir) / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def _stats(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {"min": int(min(values)), "median": float(np.median(values)), "max": int(max(values))}
