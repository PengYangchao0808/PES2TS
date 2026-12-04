"""Truth-isolated V7.0 teacher bundle ingest (the only V7 module importing ``truth_bridge``).

``build_teacher_bundle`` turns quarantined IRC frames into single-sided IRC
Curve Bundles (plan 鎼?.1: branch -> TS, ``s=0`` at the relaxed end, ``s=1``
at the TS).  Fixed order: (1) split authorization **before any read** --
``confirm`` -> ``SEALED_SPLIT_ACCESS``, unknown -> ``UNKNOWN_SPLIT``
(:func:`pes2ts_data.splits.policy.assert_sealed`), other splits ->
``SPLIT_NOT_AUTHORIZED``; (2) every read goes through ``truth_bridge`` with
this module as ``caller`` (the reader appends ``truth_access_log.jsonl``;
the log sha is the manifest ``access_log_ref``); (3) identity verification
against the truth metadata: reaction id, atomic numbers (IRC vs TS row), atom
order (identity-order direct RMSD TS vs TS frame) and the IRC index row.
The QM ``method`` is a required argument (the bridge exposes no method
accessor); it is checked against a ``method``/``level`` index column when
present and always recorded with ``method_verified``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from pes2ts_core.evaluation.irc_curve import (
    CURVE_SCHEMA_VERSION,
    IRCCurve,
    atom_order_sha256,
    rigid_transform,
)
from pes2ts_core.g0.ids import normalize_reaction_id
from pes2ts_core.utils.hashing import JSONValue, sha256_bytes, sha256_file, stable_json_dumps
from pes2ts_data import truth_bridge
from pes2ts_data.readers.rp_teacher import BUNDLE_MANIFEST_FILENAME, BUNDLE_SCHEMA_VERSION
from pes2ts_data.splits.policy import SplitViolation, assert_sealed

__all__ = [
    "AUTHORIZED_SPLITS",
    "BUNDLE_MANIFEST_FILENAME",
    "BUNDLE_SCHEMA_VERSION",
    "CALLER",
    "RPTeacherIngestError",
    "SPLICE_FACTOR",
    "SplitViolation",
    "TS_FRAME_RMSD_A",
    "build_teacher_bundle",
]

#: Teacher labels are training inputs: only the train split may build a bundle.
AUTHORIZED_SPLITS: Final[tuple[str, ...]] = ("train",)
CALLER: Final[str] = "pes2ts_data.ingest.rp_irc_teacher"
#: Branch splice: a consecutive step > SPLICE_FACTOR x median step separates the two sides.
SPLICE_FACTOR: Final[float] = 5.0
#: Identity-order TS-vs-TS-frame direct RMSD tolerance (鑴?.
TS_FRAME_RMSD_A: Final[float] = 0.05
_TRUTH_LOG: Final[str] = "truth_access_log.jsonl"


class RPTeacherIngestError(ValueError):
    """Typed ingest refusal (P2): stable ``.code`` + detail."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise RPTeacherIngestError(code, detail)


def _branches(frames: np.ndarray, ts_index: int) -> list[tuple[str, np.ndarray]]:
    """Split ``[TS, side_a..., side_b...]`` into reversed single-sided curves (end -> TS)."""
    _require(ts_index == 0, "TS_INDEX_UNSUPPORTED", f"ts_index={ts_index}; expected 0 (TS first)")
    steps = np.linalg.norm(np.diff(frames, axis=0), axis=(1, 2))
    splice = int(np.argmax(steps[1:])) + 1 if len(steps) >= 2 else 0  # outlier step between sides
    if splice == 0 or not steps[splice] > SPLICE_FACTOR * float(np.median(steps)):
        return [("side_a", frames[::-1])]
    return [("side_a", np.concatenate([frames[:1], frames[1:splice + 1]])[::-1]),
            ("side_b", np.concatenate([frames[:1], frames[splice + 1:]])[::-1])]


def build_teacher_bundle(reaction_ids: Sequence[str], *, split: str = "train", out_dir: str | Path,
                         method: str, manifests_dir: str | Path | None = None,
                         split_manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Write an IRC Curve Bundle for ``reaction_ids`` and return its manifest.

    Layout: ``<out_dir>/bundle_manifest.json`` + ``<out_dir>/curves/<id>__<side>.npz``;
    the manifest carries per-curve file sha256 values and ``bundle_sha256``
    (sha over the manifest without that field).
    """
    assert_sealed(split)                                   # 1. refusal before any read
    _require(split in AUTHORIZED_SPLITS, "SPLIT_NOT_AUTHORIZED",
             f"split {split!r} may not build a teacher bundle (authorized: {AUTHORIZED_SPLITS})")
    _require(bool(method), "METHOD_MISSING", "method is required (the bridge exposes no method accessor)")
    _require(len(reaction_ids) > 0, "REACTIONS_EMPTY", "reaction_ids is empty")
    out = Path(out_dir)
    (out / "curves").mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"manifests_dir": manifests_dir,
                              "split_manifest_path": split_manifest_path, "caller": CALLER}
    # ``load_irc_index`` takes only ``manifests_dir`` (shape-only index; no split
    # binding) 鈥?Integrator fix 2026-12-03 after the real bridge raised TypeError.
    index_rows = {str(r.get("reaction_id")): r
                  for r in truth_bridge.load_irc_index(manifests_dir=manifests_dir)}
    entries: list[dict[str, JSONValue]] = []
    seen: set[str] = set()
    for raw_id in reaction_ids:                           # 3. identity verification
        rid = normalize_reaction_id(raw_id)
        _require(rid not in seen, "REACTION_DUPLICATE", rid)
        seen.add(rid)
        doc = truth_bridge.load_irc_frames(rid, **kwargs)
        ts_row = truth_bridge.load_ts_geometry(rid, **kwargs)
        _require(str(doc["reaction_id"]) == rid == str(ts_row["reaction_id"]), "IDENTITY_MISMATCH",
                 f"bridge returned another reaction for {rid}")
        numbers = tuple(int(z) for z in doc.get("atomic_numbers") or ts_row["atomic_numbers"])
        _require(numbers == tuple(int(z) for z in ts_row["atomic_numbers"]), "ATOM_NUMBER_MISMATCH",
                 f"{rid}: IRC atomic numbers differ from the TS row")
        frames = np.asarray(doc["coordinates"], dtype=np.float64)
        _require(frames.ndim == 3 and frames.shape[1] == len(numbers) == int(doc["n_atoms"]),
                 "CURVE_SHAPE", f"{rid}: coordinates {frames.shape} vs {len(numbers)} atoms")
        row = index_rows.get(rid)
        _require(row is not None and int(row["n_frames"]) == frames.shape[0]
                 and int(row["n_atoms"]) == len(numbers), "INDEX_MISMATCH",
                 f"{rid}: IRC index row disagrees with the frames")
        level = str(row.get("method") or row.get("level") or method)
        _require(level == method, "METHOD_MISMATCH", f"{rid}: index method {level!r} != {method!r}")
        ts_xyz = np.asarray(ts_row["coordinates"], dtype=np.float64).reshape(frames.shape[1], 3)
        ts_index = int(row.get("ts_index", 0))
        # Integrator fix 2026-12-03 (Agent E finding): ~30% of ts.parquet rows are
        # rigid-body displaced copies of the IRC TS frame (identity-order RMSD 2.5-6
        # 脜, Kabsch RMSD 0.000 脜, identical elements/order).  The check protects atom
        # ORDER, so compare after a Kabsch superposition; keep the direct value too.
        rot, trans = rigid_transform(frames[ts_index], ts_xyz)
        aligned = frames[ts_index] @ rot.T + trans
        kabsch_rmsd = float(np.sqrt(((aligned - ts_xyz) ** 2).sum(axis=(1, 2)).mean()))
        direct_rmsd = float(np.sqrt(((frames[ts_index] - ts_xyz) ** 2).sum(axis=(1, 2)).mean()))
        _require(kabsch_rmsd <= TS_FRAME_RMSD_A, "ATOM_ORDER_MISMATCH",
                 f"{rid}: Kabsch RMSD TS vs TS frame {kabsch_rmsd:.3f} A > {TS_FRAME_RMSD_A} "
                 f"(direct {direct_rmsd:.3f} A)")
        _require(float(direct[ts_index]) <= TS_FRAME_RMSD_A, "ATOM_ORDER_MISMATCH",
        for side, branch in _branches(frames, ts_index):
            curve = IRCCurve.from_frames(branch, numbers)
            rel = f"curves/{rid}__{side}.npz"
            curve.save(out / rel)
            entries.append({
                "reference_irc_id": f"{rid}::{side}", "file": rel, "schema_version": CURVE_SCHEMA_VERSION,
                "method": method, "n_atoms": curve.n_atoms, "n_frames": curve.n_frames,
                "arc_length": curve.arc_length, "atom_order_sha256": atom_order_sha256(numbers),
                "content_sha256": curve.content_sha256, "file_sha256": sha256_file(out / rel),
            })
    log_path = Path(manifests_dir or truth_bridge.DEFAULT_MANIFESTS_DIR) / _TRUTH_LOG
    _require(log_path.is_file(), "ACCESS_LOG_MISSING", f"{log_path} was not written by the bridge")
    manifest: dict[str, JSONValue] = {
        "schema_version": BUNDLE_SCHEMA_VERSION, "split": split, "method": method,
        "method_verified": any("method" in r or "level" in r for r in index_rows.values()),
        "caller": CALLER, "access_log_ref": f"{_TRUTH_LOG}#{sha256_file(log_path)}", "curves": entries,
    }
    manifest["bundle_sha256"] = sha256_bytes(stable_json_dumps(manifest).encode("utf-8"))
    (out / BUNDLE_MANIFEST_FILENAME).write_text(stable_json_dumps(manifest) + "\n", encoding="utf-8")
    return manifest
