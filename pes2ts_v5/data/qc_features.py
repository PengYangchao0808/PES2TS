"""Stage-2 eg11 QC feature adapter for the real screening path.

Reads the sealed stage-2 hot-tensor store (``force_key_s<seed>``,
``force_event_s<seed>``, ``force_env_s<seed>`` + masks/offsets/normalisation)
and builds the frozen :class:`DecoderQCInputsV1` view per frame:

* MOVE ``move_qc[K,12]`` — columns ``E, Fp, Fk[9], Fe`` (fixed order):
  E/Fe are broadcast per key via the graph row, Fk[9] is the stage-2 hot
  columns ``[||F~||, ch1..ch7, ch0 placeholder]`` (ch0 exact 0 / mask false),
  Fp is the mask-aware mean of the incident-event Fp values (0 / mask false
  when no valid incident event);
* PROCESS ``graph_qc[G,1] = E`` and ``pair_qc[M,1] = Fp`` per event pair.

Disabled groups are zeroed and their masks forced false (masked_qc applies the
same rule again in the decoders, so the path is exact-zero by construction).
Key/event row order follows the forward view's ``key_index`` / ``pair_index``
(local node rows); ``validate_qc_alignment`` cross-checks it against the
stage-2 slot order on the same stratified positions W3 uses.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import numpy as np

from pes2ts_v5.models.dual_decoder.contracts import DualDecoderError

MOVE_QC_COLS: Final[tuple[str, ...]] = (
    "E", "Fp",
    "Fk_norm", "Fk_ch1", "Fk_ch2", "Fk_ch3", "Fk_ch4", "Fk_ch5", "Fk_ch6",
    "Fk_ch7", "Fk_ch0", "Fe")
MOVE_QC_SLICES: Final[dict[str, tuple[int, int]]] = {
    "E": (0, 1), "Fp": (1, 2), "Fk": (2, 11), "Fe": (11, 12)}
QC_GROUPS: Final[tuple[str, ...]] = ("E", "Fp", "Fk", "Fe", "ALIGN")   # all declarable groups
QC_GROUP_CANON: Final[dict[str, str]] = {
    "E": "E", "FP": "Fp", "FK": "Fk", "FE": "Fe", "ALIGN": "ALIGN"}
#: E energy zero-point -> store array / mask (x0 = historical eg11; start = online-legal).
E_ARRAY_BY_REFERENCE: Final[dict[str, str]] = {
    "x0": "delta_energy", "start": "energy_from_start"}
E_MASK_BY_REFERENCE: Final[dict[str, str]] = {"x0": "mask_E", "start": "mask_Efs"}
GRAPH_QC_WIDTH: Final[dict[str, int]] = {"eg11": 1, "eg11_es": 2}


class QCLoadError(DualDecoderError):
    """Typed refusal of the QC feature store."""


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class QCFeatureStore:
    """Memmap reader for the sealed stage-2 eg11 QC store."""

    def __init__(self, directory: str | Path, *, seed: int = 17,
                 energy_reference: str = "x0", qc_schema: str = "eg11") -> None:
        self.directory = Path(directory)
        manifest_path = self.directory / "feature_manifest.json"
        if not manifest_path.is_file():
            raise QCLoadError("V661_QC_MANIFEST",
                              f"{manifest_path} missing")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha256 = _sha256(manifest_path)
        self.seed = int(seed)
        self.energy_reference = str(energy_reference)
        self.qc_schema = str(qc_schema)
        # Fail-closed: x0 (historical, online-illegal) and start references never co-exist.
        declared = str(self.manifest.get("energy_reference", "x0"))
        problems = {
            "unknown energy_reference": self.energy_reference not in E_ARRAY_BY_REFERENCE,
            "manifest energy_reference != requested": declared != self.energy_reference,
            "start-referenced store carries delta_energy.npy": (
                self.energy_reference == "start"
                and (self.directory / "delta_energy.npy").exists()),
            "unknown qc_schema": self.qc_schema not in GRAPH_QC_WIDTH,
            "eg11_es requires energy_reference='start'": (
                self.qc_schema == "eg11_es" and self.energy_reference != "start"),
            "eg11 requires energy_reference='x0'": (
                self.qc_schema == "eg11" and self.energy_reference != "x0"),
        }
        for why, bad in problems.items():
            if bad:
                raise QCLoadError("V661_QC_ENERGY_REFERENCE" if "schema" not in why
                                  else "V661_QC_SCHEMA",
                                  f"{why} (store={self.directory}, manifest={declared!r}, "
                                  f"requested={self.energy_reference!r}/{self.qc_schema!r})")
        e_array = E_ARRAY_BY_REFERENCE[self.energy_reference]
        e_mask = E_MASK_BY_REFERENCE[self.energy_reference]
        required = ["positions", "key_offsets", "event_offsets",
                    e_array, e_mask, "force_valid",
                    "force_env_s%d" % seed, "mask_Fe_s%d" % seed,
                    "force_key_s%d" % seed, "mask_Fk_s%d" % seed,
                    "force_event_s%d" % seed, "mask_Fp_s%d" % seed]
        if self.qc_schema == "eg11_es":
            required += ["align_fdr", "mask_align"]
        self.graph_qc_width = GRAPH_QC_WIDTH[self.qc_schema]
        self.arrays: dict[str, np.ndarray] = {}
        for name in required:
            path = self.directory / f"{name}.npy"
            if not path.is_file():
                raise QCLoadError("V661_QC_ARRAY", f"{path} missing")
            self.arrays[name] = np.load(path, mmap_mode="r")
        self._e_array, self._e_mask = e_array, e_mask
        self.positions = self.arrays["positions"]
        norm_path = self.directory / f"normalization_{seed}.json"
        self.scales = json.loads(norm_path.read_text(encoding="utf-8")) \
            if norm_path.is_file() else {}
        if int(self.positions.size) != int(
                self.manifest.get("n_positions", self.positions.size)):
            raise QCLoadError("V661_QC_POSITIONS", "position count mismatch")

    def row_of(self, position: int) -> int:
        index = int(np.searchsorted(self.positions, int(position)))
        if index >= int(self.positions.size) or \
                int(self.positions[index]) != int(position):
            raise QCLoadError("V661_QC_POSITION",
                              f"position {position} not in stage-2 store")
        return index

    def frame_arrays(self, position: int) -> dict[str, Any]:
        """Raw per-position QC slices (stage-2 order)."""
        row = self.row_of(position)
        arrays = self.arrays
        k_lo = int(arrays["key_offsets"][row])
        k_hi = int(arrays["key_offsets"][row + 1])
        e_lo = int(arrays["event_offsets"][row])
        e_hi = int(arrays["event_offsets"][row + 1])
        seed = self.seed
        return {
            "row": row,
            "E": float(np.asarray(arrays[self._e_array]).reshape(-1)[row]),
            "E_mask": bool(np.asarray(arrays[self._e_mask]).reshape(-1)[row]),
            "align": (float(np.asarray(arrays["align_fdr"]).reshape(-1)[row])
                      if "align_fdr" in arrays else 0.0),
            "align_mask": (bool(np.asarray(arrays["mask_align"]).reshape(-1)[row])
                           if "mask_align" in arrays else False),
            "force_valid": bool(
                np.asarray(arrays["force_valid"]).reshape(-1)[row]),
            "Fk": np.array(arrays[f"force_key_s{seed}"][k_lo:k_hi],
                           dtype=np.float32),
            "Fk_mask": bool(np.asarray(
                arrays[f"mask_Fk_s{seed}"]).reshape(-1)[row]),
            "Fe": float(np.asarray(
                arrays[f"force_env_s{seed}"]).reshape(-1)[row]),
            "Fe_mask": bool(np.asarray(
                arrays[f"mask_Fe_s{seed}"]).reshape(-1)[row]),
            "Fp": np.array(arrays[f"force_event_s{seed}"][e_lo:e_hi],
                           dtype=np.float32).reshape(-1),
            "Fp_mask": bool(np.asarray(
                arrays[f"mask_Fp_s{seed}"]).reshape(-1)[row]),
            "key_lo": k_lo, "key_hi": k_hi,
            "event_lo": e_lo, "event_hi": e_hi,
        }

    def build_qc(self, position: int, *, key_index: np.ndarray,
                 pair_index: np.ndarray,
                 qc_groups: tuple[str, ...],
                 qc_schema: str | None = None) -> dict[str, Any]:
        """Per-frame QC dict consumed by ``FrameArrays.qc``/``_collate_qc``."""
        qc_schema = str(qc_schema if qc_schema is not None else self.qc_schema)
        if qc_schema != self.qc_schema:
            raise QCLoadError(
                "V661_QC_SCHEMA",
                f"store opened for {self.qc_schema!r}, build_qc got {qc_schema!r}")
        width = GRAPH_QC_WIDTH[qc_schema]
        arrays = self.frame_arrays(position)
        n_keys = int(np.asarray(key_index).shape[0])
        n_pairs = int(np.asarray(pair_index).shape[1])
        move_qc = np.zeros((n_keys, 12), dtype=np.float32)
        move_mask = np.zeros((n_keys, 12), dtype=bool)
        graph_qc = np.zeros((1, width), dtype=np.float32)
        graph_mask = np.zeros((1, width), dtype=bool)
        pair_qc = np.zeros((n_pairs, 1), dtype=np.float32)
        pair_mask = np.zeros((n_pairs, 1), dtype=bool)
        enabled = {QC_GROUP_CANON.get(str(name).upper(), str(name).upper())
                   for name in qc_groups}
        for name in enabled:
            if name not in QC_GROUPS:
                raise QCLoadError("V661_QC_GROUP",
                                  f"unknown QC group {name!r}")
        equity_mask = bool(arrays["E_mask"]) and bool(arrays["force_valid"])
        if "E" in enabled and equity_mask:
            move_qc[:, 0] = arrays["E"]
            move_mask[:, 0] = True
            graph_qc[0, 0] = arrays["E"]
            graph_mask[0, 0] = True
        if "Fk" in enabled and bool(arrays["Fk_mask"]):
            fk = arrays["Fk"]
            key_ok = int(fk.shape[0]) == n_keys
            if key_ok and fk.size:
                move_qc[:, 2:11] = fk
                move_mask[:, 2:11] = True
                move_mask[:, 10] = False  # ch0 placeholder: always masked
        if "Fe" in enabled and bool(arrays["Fe_mask"]):
            move_qc[:, 11] = arrays["Fe"]
            move_mask[:, 11] = True
        if "Fp" in enabled and bool(arrays["Fp_mask"]):
            fp = arrays["Fp"]
            if fp.size == n_pairs:
                pair_qc[:, 0] = fp
                pair_mask[:, 0] = True
                # aggregate to incident keys: mask-aware mean over valid events
                key_nodes = np.asarray(key_index, dtype=np.int64)
                pairs = np.asarray(pair_index, dtype=np.int64)
                sums = np.zeros(n_keys, dtype=np.float64)
                counts = np.zeros(n_keys, dtype=np.int64)
                for side in range(2):
                    rows = pairs[side]
                    np.add.at(sums, np.searchsorted(key_nodes, rows),
                              fp.astype(np.float64))
                    np.add.at(counts, np.searchsorted(key_nodes, rows), 1)
                hit = counts > 0
                move_qc[hit, 1] = (sums[hit] / counts[hit]).astype(np.float32)
                move_mask[hit, 1] = True
        # apply group switch once more (exact zero + mask false when disabled)
        for name, (lo, hi) in MOVE_QC_SLICES.items():   # ALIGN is graph-only
            if name not in enabled:
                move_qc[:, lo:hi] = 0.0
                move_mask[:, lo:hi] = False
        if "E" not in enabled:
            graph_qc[:, 0] = 0.0
            graph_mask[:, 0] = False
        # ALIGN (eg11_es, graph QC column 1): value+mask when enabled & available, else exact 0.
        if width >= 2:
            if "ALIGN" in enabled and bool(arrays["align_mask"]):
                graph_qc[0, 1] = arrays["align"]
                graph_mask[0, 1] = True
            else:
                graph_qc[:, 1] = 0.0
                graph_mask[:, 1] = False
        if "Fp" not in enabled:
            pair_qc[:] = 0.0
            pair_mask[:] = False
        return {
            "move_qc": move_qc, "move_mask": move_mask,
            "process_graph_qc": graph_qc,
            "process_graph_mask": graph_mask,
            "process_pair_qc": pair_qc,
            "process_pair_mask": pair_mask,
            "qc_groups": tuple(qc_groups),
            "qc_schema": str(qc_schema),
            "energy_reference": self.energy_reference,
        }

    def identity(self) -> dict[str, str]:
        return {"qc_feature_manifest": str(
            self.directory / "feature_manifest.json"),
            "qc_feature_manifest_sha256": self.manifest_sha256,
            "qc_seed": str(self.seed),
            "qc_energy_reference": self.energy_reference}


__all__ = ["MOVE_QC_COLS", "MOVE_QC_SLICES", "QC_GROUPS", "QCLoadError",
           "QCFeatureStore"]
