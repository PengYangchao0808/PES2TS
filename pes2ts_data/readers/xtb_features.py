"""xTB QC feature sidecar for V6.1 ``eg11`` (Zone 2, torch-free, Parquet-only).

Offline builder + memmap reader for the frozen xTB channel: single conversion
point (``F = -51.4220674763 * grad`` eV/Å; ``E_ev = 27.211386245988 * (E-E_x0)``
with a float64 difference before the float32 cast), E/Fp/Fk/Fe channel math,
mask semantics (mask first -> exact zero; true zero keeps ``mask=True``; no
NaN/Inf), CRG equal-weight scale fitting from each seed's inner-train only,
zero-leakage guards (no dev/family in pool builds; ``SEALED_SPLIT_ACCESS``
before any confirm read) and the versioned memmap/cache layout.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..splits.policy import SplitViolation, assert_sealed
from ._common import ReaderError

__all__ = [
    "CHANNELS", "FORCE_CONV", "FORCE_EPS", "HA_TO_EV", "SCALE_FLOOR", "SCHEMA",
    "FeatureStore", "X0_JOINED", "X0_NEAR_TS_REPLICA", "X0_NONE", "XtbFeatureError",
    "assert_no_nan_inf", "assert_pool_build_scope", "assign_inner_split",
    "delta_energy_ev", "env_force_rms", "event_force_signed", "fit_equal_weight_scale",
    "force_from_gradient", "key_force_hot", "load_feature_store", "masked_zero",
    "radial_compression", "refuse_confirm_read", "sha256_file", "write_feature_store",
]

HA_TO_EV = 27.211386245988          # 1 Ha in eV (single campaign conversion point)
BOHR_TO_ANGSTROM = 0.529177210903   # 1 Bohr in Å
FORCE_CONV = -HA_TO_EV / BOHR_TO_ANGSTROM  # = -51.4220674763 eV/Å per Ha/Bohr
FORCE_EPS = 1e-12                   # eV/Å or Å guard for norms
SCALE_FLOOR = 1e-12                 # physical scale floor
SCHEMA = "v61_xtb_qc_eg11_v1"
CHANNELS = ("E", "Fp", "Fk", "Fe")  # eg11 only; no egbq13/WBO/charge fields
X0_JOINED, X0_NEAR_TS_REPLICA, X0_NONE = 0, 1, 255
ARRAY_NAMES = ("positions", "delta_energy", "energy_ev_current", "force_offsets",
               "force_ev_per_angstrom", "force_valid", "key_offsets", "event_offsets", "force_key",
               "force_key_mask", "force_event", "force_event_mask", "force_env",
               "x0_global_frame_id", "x0_frame_key", "x0_energy_ev", "x0_binding_rule",
               "intent_direction", "mask_E", "mask_Fp", "mask_Fk", "mask_Fe")


class XtbFeatureError(ReaderError):
    """Typed refusal for xTB sidecar build/read problems."""


# ---------------------------------------------------------------- conversions
def force_from_gradient(gradient: np.ndarray) -> np.ndarray:
    """``gradient_hartree_per_bohr[3N] -> [N,3]`` forces in eV/Å (float32)."""
    grad = np.asarray(gradient, dtype=np.float64)
    if grad.size % 3:
        raise XtbFeatureError("GRADIENT_SHAPE", f"gradient length {grad.size} is not 3N")
    return (FORCE_CONV * grad).reshape(-1, 3).astype(np.float32)


def delta_energy_ev(energy_now_hartree: Any, energy_x0_hartree: Any) -> np.ndarray:
    """``27.211386245988 * (E_now - E_x0)``: float64 difference, float32 output."""
    diff = (np.asarray(energy_now_hartree, dtype=np.float64)
            - np.asarray(energy_x0_hartree, dtype=np.float64))
    return np.atleast_1d((HA_TO_EV * diff).astype(np.float32))


def radial_compression(force: np.ndarray, scale: float) -> np.ndarray:
    """``(F / max(||F||, 1e-12)) * arcsinh(||F|| / s)`` — multiply, not divide."""
    f = np.asarray(force, dtype=np.float64)
    if not np.isfinite(scale) or float(scale) <= 0.0:
        raise XtbFeatureError("BAD_SCALE", f"radial scale must be > 0, got {scale!r}")
    norm = np.linalg.norm(f, axis=-1, keepdims=True)
    return ((f / np.maximum(norm, FORCE_EPS)) * np.arcsinh(norm / float(scale))).astype(np.float32)


def event_force_signed(force: np.ndarray, coords: np.ndarray, index_i: np.ndarray,
                       index_j: np.ndarray, signs: np.ndarray,
                       force_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``Fp = s*((F_i-F_j).unit(r_j-r_i))/2`` (eV/Å) + mask; i/j swap symmetric."""
    f = np.asarray(force, dtype=np.float64)
    r = np.asarray(coords, dtype=np.float64)
    ii, jj, s = (np.asarray(a) for a in (index_i, index_j, signs))
    vector = r[jj] - r[ii]
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    valid = np.asarray(norm[..., 0] > FORCE_EPS)
    unit = vector / np.maximum(norm, FORCE_EPS)
    proj = np.einsum("...k,...k->...", f[ii] - f[jj], unit) / 2.0
    if force_valid is not None:
        fv = np.asarray(force_valid, dtype=bool)
        valid = valid & fv[..., ii] & fv[..., jj]
    return (np.asarray(s, dtype=np.float64) * proj)[..., None].astype(np.float32), valid


def key_force_hot(force: np.ndarray, key_index: np.ndarray, basis: np.ndarray, scale: float,
                  force_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``Fk`` hot tensor ``[...,K,9]``: compressed norm + 8 ``key_v`` projections."""
    f = np.asarray(force, dtype=np.float64)
    keys = np.asarray(key_index, dtype=np.int64)
    b = np.asarray(basis, dtype=np.float64)
    compressed = radial_compression(f[..., keys, :], scale).astype(np.float64)
    cnorm = np.linalg.norm(compressed, axis=-1, keepdims=True)
    bnorm = np.linalg.norm(b, axis=-1)
    valid = bnorm > FORCE_EPS
    unit = b / np.maximum(bnorm[..., None], FORCE_EPS)
    proj = np.einsum("...ki,...kbi->...kb", compressed, unit)
    if force_valid is not None:
        valid = valid & np.asarray(force_valid, dtype=bool)[..., keys][..., None]
    return np.concatenate([cnorm, proj], axis=-1).astype(np.float32), valid


def env_force_rms(force: np.ndarray, env_mask: np.ndarray,
                  force_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``Fe = sqrt(mean_{j in env} dot(F_j,F_j))`` + mask (env non-empty, forces valid)."""
    f = np.asarray(force, dtype=np.float64)
    env = np.asarray(env_mask, dtype=bool)
    count = env.sum(axis=-1)
    sq = np.einsum("...k,...k->...", f, f)
    valid = count > 0
    if force_valid is not None:
        valid = valid & (~env | np.asarray(force_valid, dtype=bool)).all(axis=-1)
    return (np.sqrt((sq * env).sum(axis=-1) / np.maximum(count, 1))[..., None]).astype(np.float32), valid


def masked_zero(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mask first, then write an *exact* zero; a true zero keeps ``mask=True``."""
    v, m = np.asarray(values), np.asarray(mask, dtype=bool)
    if v.shape[0] != m.shape[0]:
        raise XtbFeatureError("MASK_SHAPE", f"values {v.shape} vs mask {m.shape}")
    out = np.where(m.reshape((-1,) + (1,) * (v.ndim - 1)), v, 0)
    assert_no_nan_inf(out, "masked_zero")
    return out


def assert_no_nan_inf(values: np.ndarray, name: str) -> None:
    """Reject any NaN/Inf in a float array."""
    arr = np.asarray(values)
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise XtbFeatureError("NONFINITE", f"{name} contains NaN/Inf")


# ------------------------------------------------- equal-weight CRG normalization
def fit_equal_weight_scale(values: np.ndarray, valid: np.ndarray, groups: np.ndarray,
                           *, floor: float = SCALE_FLOOR) -> dict[str, Any]:
    """CRG equal-weight weighted median of ``|value|`` over valid entities.

    Each entity gets ``weight = 1/(G_valid * n_g)``; the scale is the value where
    the cumulative weight first reaches 0.5.  If it is zero, refit on non-zero
    values; an all-zero channel records ``degenerate_scale`` (scale 1.0).
    """
    v = np.abs(np.asarray(values, dtype=np.float64).ravel())
    m = np.asarray(valid, dtype=bool).ravel()
    g = np.asarray(groups).ravel()
    if not (v.shape == m.shape == g.shape):
        raise XtbFeatureError("FIT_SHAPE", "values/valid/groups shape mismatch")
    keep = m & np.isfinite(v)
    total = int(keep.sum())
    if total == 0:
        return {"scale": 1.0, "status": "no_valid_values", "n_entities": 0,
                "n_groups": 0, "degenerate": True, "fallback": "no_valid_values"}
    v, g = v[keep], g[keep]
    gs = np.unique(g)
    slot = np.searchsorted(gs, g)
    counts = np.bincount(slot, minlength=gs.size).astype(np.float64)
    weights = 1.0 / (gs.size * counts[slot])
    order = np.argsort(v, kind="stable")
    v, weights = v[order], weights[order]
    cum = np.cumsum(weights)
    median = float(v[int(np.searchsorted(cum, 0.5 * cum[-1] * (1 - 1e-12), side="left"))])
    fallback = "none"
    if median == 0.0:
        nz = v > 0.0
        if not nz.any():
            return {"scale": 1.0, "status": "degenerate_scale", "n_entities": total,
                    "n_groups": int(gs.size), "degenerate": True, "fallback": "all_valid_zero"}
        v, weights = v[nz], weights[nz]
        cum = np.cumsum(weights)
        median = float(v[int(np.searchsorted(cum, 0.5 * cum[-1] * (1 - 1e-12), side="left"))])
        fallback = "refit_on_nonzero"
    status = "ok"
    if median < floor:
        median, status = float(floor), "floor_applied"
    return {"scale": median, "status": status, "n_entities": total,
            "n_groups": int(gs.size), "degenerate": False, "fallback": fallback}


def assign_inner_split(crg_ids: Sequence[str], seed: int, *, valid_fraction: float = 0.2,
                       salt: str = "v61_eg11") -> tuple[np.ndarray, np.ndarray]:
    """Deterministic CRG-level inner split; returns ``(inner_train, inner_val)``."""
    cut = int(round(100 * float(valid_fraction)))
    codes = np.array([int(hashlib.sha256(f"{salt}:{int(seed)}:{str(c)}".encode()).hexdigest()[:8], 16) % 100
                      for c in crg_ids], dtype=np.int16)
    valid = codes < cut
    return ~valid, valid


# ------------------------------------------------------------------- guards
def refuse_confirm_read(name: str, *, confirm_read: bool = False) -> None:
    """Raise ``SEALED_SPLIT_ACCESS`` before any sealed/confirm split read."""
    assert_sealed(name, allow_confirm=bool(confirm_read))


def assert_pool_build_scope(build_curve_ids: Sequence[str], forbidden_curve_ids: Sequence[str], *,
                            context: str = "pool feature build") -> None:
    """Reject eval assets in the pool build: confirm -> ``SEALED_SPLIT_ACCESS``,
    dev/family -> ``EVAL_ASSET_READ`` (both :class:`SplitViolation`)."""
    build = {str(c) for c in build_curve_ids}
    forbidden = {str(c) for c in forbidden_curve_ids}
    sealed = sorted(c for c in build if c in forbidden and c.startswith("confirm"))
    if sealed:
        raise SplitViolation("SEALED_SPLIT_ACCESS",
                             f"{context}: confirm id(s) requested, e.g. {sealed[:5]}", split="confirm")
    overlap = sorted(build & forbidden)
    if overlap:
        raise SplitViolation("EVAL_ASSET_READ",
                             f"{context}: {len(overlap)} evaluation-set id(s) would be read, "
                             f"e.g. {overlap[:5]}", split="pool")


# --------------------------------------------------------------- store writer
def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_array(name: str, arr: np.ndarray, s: int, arrays: Mapping[str, np.ndarray]) -> None:
    if name == "positions":
        ok = arr.dtype == np.int64 and arr.shape == (s,) and (s < 2 or bool(np.all(np.diff(arr) > 0)))
        if not ok:
            raise XtbFeatureError("ARRAY_SCHEMA", "positions must be strictly ascending int64[S]")
    elif name in ("force_offsets", "key_offsets", "event_offsets"):
        if arr.dtype != np.int64 or arr.shape != (s + 1,):
            raise XtbFeatureError("ARRAY_SCHEMA", f"{name}: expect int64[{s + 1}]")
        if arr.size and (arr[0] != 0 or bool(np.any(np.diff(arr) < 0))):
            raise XtbFeatureError("OFFSETS", f"{name} must start at 0 and be monotone")
    elif name in ("mask_E", "mask_Fp", "mask_Fk", "mask_Fe", "force_valid"):
        if arr.dtype != np.bool_ or arr.shape[:1] != (s,):
            raise XtbFeatureError("ARRAY_SCHEMA", f"{name}: expect bool[S]")
    elif name in ("delta_energy", "energy_ev_current", "x0_energy_ev") and arr.shape[:1] != (s,):
        raise XtbFeatureError("ARRAY_SCHEMA", f"{name}: expect [S,1]")
    if arr.dtype.kind == "f":
        assert_no_nan_inf(arr, name)
    mask = arrays.get("mask_E")
    if name == "delta_energy" and mask is not None:
        if not np.all(np.asarray(mask, bool) | (arr.reshape(s, -1) == 0).all(axis=1)):
            raise XtbFeatureError("MASK_ZERO", "delta_energy: masked entries must be exact zero")


def write_feature_store(out_root: str | Path, build_id: str, arrays: Mapping[str, np.ndarray],
                        coverage: pa.Table, normalizations: Mapping[int, Mapping[str, Any]],
                        manifest: Mapping[str, Any], *, overwrite: bool = False) -> Path:
    """Atomically publish ``<out_root>/<build_id>/`` (temp dir -> rename)."""
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    final, tmp = root / build_id, root / f"{build_id}.tmp-{os.getpid()}"
    if final.exists():
        if not overwrite:
            raise XtbFeatureError("BUILD_EXISTS", f"{final} already exists")
        shutil.rmtree(final)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    s = int(np.asarray(arrays["positions"]).size)
    inventory: dict[str, dict[str, Any]] = {}
    try:
        for name in ARRAY_NAMES:
            if name not in arrays:
                continue
            arr = np.ascontiguousarray(arrays[name])
            _check_array(name, arr, s, arrays)
            np.save(tmp / f"{name}.npy", arr)
            inventory[name] = {"dtype": str(arr.dtype), "shape": list(arr.shape),
                               "bytes": int(arr.nbytes), "sha256": sha256_file(tmp / f"{name}.npy")}
        pq.write_table(coverage, str(tmp / "coverage.parquet"), compression="zstd")
        inventory["coverage.parquet"] = {"bytes": (tmp / "coverage.parquet").stat().st_size,
                                         "sha256": sha256_file(tmp / "coverage.parquet"),
                                         "rows": int(coverage.num_rows)}
        for seed, payload in normalizations.items():
            path = tmp / f"normalization_{int(seed)}.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            inventory[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        doc = dict(manifest)
        doc.update({"schema": SCHEMA, "build_id": build_id,
                    "published_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_positions": s,
                    "arrays": inventory})
        doc.setdefault("array_schema_digest", hashlib.sha256(json.dumps(
            {k: v["sha256"] for k, v in sorted(inventory.items())}, sort_keys=True).encode()).hexdigest())
        (tmp / "feature_manifest.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


class FeatureStore:
    """Read-only memmap view over a published ``03_feature_cache/<build_id>/`` store."""

    def __init__(self, path: str | Path) -> None:
        self.root = Path(path)
        manifest_path = self.root / "feature_manifest.json"
        if not manifest_path.exists():
            raise XtbFeatureError("STORE_MISSING", f"no feature_manifest.json under {self.root}")
        self.manifest: dict = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != SCHEMA:
            raise XtbFeatureError("STORE_SCHEMA", f"unexpected schema {self.manifest.get('schema')!r}")
        self.arrays = {name: np.load(self.root / f"{name}.npy", mmap_mode="r")
                       for name in ARRAY_NAMES if (self.root / f"{name}.npy").exists()}
        self.positions = np.asarray(self.arrays["positions"])

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.arrays:
            raise XtbFeatureError("STORE_ARRAY", f"array {name!r} not in store")
        return self.arrays[name]

    def coverage(self) -> pa.Table:
        return pq.read_table(self.root / "coverage.parquet")

    def normalization(self, seed: int) -> dict:
        path = self.root / f"normalization_{int(seed)}.json"
        if not path.exists():
            raise XtbFeatureError("STORE_NORMALIZATION", f"normalization_{seed}.json missing")
        return json.loads(path.read_text(encoding="utf-8"))

    def rows_for(self, wanted: Sequence[int]) -> np.ndarray:
        """Row indices for strictly ascending ``wanted`` positions (typed refusal)."""
        q = np.asarray(wanted, dtype=np.int64)
        if q.size and not bool(np.all(np.diff(q) > 0)):
            raise XtbFeatureError("POSITIONS", "gather positions must be strictly ascending")
        idx = np.clip(np.searchsorted(self.positions, q), 0, max(0, self.positions.size - 1))
        if self.positions.size == 0 or not np.array_equal(self.positions[idx], q):
            raise XtbFeatureError("POSITION_MISSING", "requested position(s) absent from store")
        return idx


def load_feature_store(path: str | Path) -> FeatureStore:
    """Load a published feature store (memmap, read-only)."""
    return FeatureStore(path)
