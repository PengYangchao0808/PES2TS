"""Read-only loader for V7.0 IRC Curve Bundle directories (never imports ``truth_bridge``).

``RPTeacherReader`` validates, on **every** read, the manifest sha
(``bundle_sha256``), the per-curve file sha256, the curve content sha, the
reference identity, the atomic numbers / atom order and the QM method against
the manifest; any mismatch is a typed :class:`RPTeacherReadError`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import numpy as np

from pes2ts_core.evaluation.irc_curve import (
    CURVE_SCHEMA_VERSION,
    IRCCurve,
    IRCCurveBundle,
    atom_order_sha256,
)
from pes2ts_core.utils.hashing import sha256_bytes, sha256_file, stable_json_dumps
from pes2ts_core.utils.jsonio import read_json

__all__ = ["BUNDLE_MANIFEST_FILENAME", "BUNDLE_SCHEMA_VERSION", "READER_VERSION", "RPTeacherReadError",
           "RPTeacherReader"]

READER_VERSION: Final[str] = "rp_teacher_reader_v1"
#: Bundle layout contract shared with the (truth-side) ingest, which imports it from here.
BUNDLE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_irc_teacher_bundle_v1"
BUNDLE_MANIFEST_FILENAME: Final[str] = "bundle_manifest.json"


class RPTeacherReadError(ValueError):
    """Typed read refusal: stable ``.code`` + detail."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise RPTeacherReadError(code, detail)


class RPTeacherReader:
    """Open one bundle directory; ``load(reference_irc_id)`` returns a verified bundle.

    ``expected_method`` / ``expected_atomic_numbers`` add caller-side pins on
    top of the manifest (typed ``METHOD_MISMATCH`` / ``ATOM_NUMBER_MISMATCH``).
    """

    def __init__(self, bundle_dir: str | Path, *, expected_method: str | None = None,
                 expected_atomic_numbers: tuple[int, ...] | None = None) -> None:
        self.root = Path(bundle_dir)
        self.expected_method = expected_method
        self.expected_atomic_numbers = expected_atomic_numbers
        manifest_path = self.root / BUNDLE_MANIFEST_FILENAME
        _require(manifest_path.is_file(), "BUNDLE_MISSING", f"{manifest_path} not found")
        m: dict[str, Any] = dict(read_json(manifest_path))
        _require(m.get("schema_version") == BUNDLE_SCHEMA_VERSION, "BUNDLE_SCHEMA",
                 f"expected {BUNDLE_SCHEMA_VERSION}, got {m.get('schema_version')!r}")
        body = dict(m)
        body.pop("bundle_sha256", None)
        _require(str(m.get("bundle_sha256")) == sha256_bytes(stable_json_dumps(body).encode("utf-8")),
                 "BUNDLE_SHA_MISMATCH", "manifest sha does not match bundle_sha256")
        _require(isinstance(m.get("curves"), list) and m["curves"], "BUNDLE_EMPTY", "no curves")
        self._index: dict[str, dict[str, Any]] = {}
        for entry in m["curves"]:
            _require(isinstance(entry, dict) and str(entry.get("reference_irc_id")), "BUNDLE_ENTRY",
                     "curve entry without reference_irc_id")
            self._index[str(entry["reference_irc_id"])] = entry
        self.manifest = m

    @property
    def reference_ids(self) -> tuple[str, ...]:
        return tuple(self._index)

    @property
    def bundle_sha256(self) -> str:
        return str(self.manifest["bundle_sha256"])

    def _verify_identity(self, entry: dict[str, Any], curve: IRCCurve) -> None:
        rid = str(entry["reference_irc_id"])
        method = entry.get("method")
        _require(method == self.manifest.get("method"), "METHOD_MISMATCH",
                 f"{rid}: {method!r} != bundle {self.manifest.get('method')!r}")
        _require(self.expected_method is None or method == self.expected_method, "METHOD_MISMATCH",
                 f"{rid}: {method!r} != expected {self.expected_method!r}")
        _require(entry.get("atom_order_sha256") == atom_order_sha256(curve.atomic_numbers),
                 "ATOM_ORDER_MISMATCH", f"{rid}: atom order sha differs")
        _require(self.expected_atomic_numbers is None
                 or tuple(curve.atomic_numbers) == self.expected_atomic_numbers, "ATOM_NUMBER_MISMATCH",
                 f"{rid}: {tuple(curve.atomic_numbers)} != {self.expected_atomic_numbers}")

    def load(self, reference_irc_id: str) -> IRCCurveBundle:
        """Read and fully verify one curve; returns the identity-bound bundle."""
        entry = self._index.get(reference_irc_id)
        _require(entry is not None, "REFERENCE_UNKNOWN",
                 f"{reference_irc_id!r} is not in the bundle ({len(self._index)} curves)")
        path = self.root / str(entry["file"])
        _require(path.is_file(), "CURVE_MISSING", f"{path} not found")
        _require(sha256_file(path) == entry.get("file_sha256"), "CURVE_SHA_MISMATCH",
                 f"{reference_irc_id}: file sha256 differs from the manifest")
        curve = IRCCurve.load(path)
        _require(str(entry.get("schema_version")) == CURVE_SCHEMA_VERSION, "CURVE_SCHEMA",
                 f"{reference_irc_id}: schema differs")
        _require(curve.content_sha256 == entry.get("content_sha256"), "CURVE_CONTENT_MISMATCH",
                 f"{reference_irc_id}: curve content sha differs")
        _require(int(entry["n_atoms"]) == curve.n_atoms and int(entry["n_frames"]) == curve.n_frames,
                 "CURVE_SHAPE", f"{reference_irc_id}: shape differs from the manifest")
        _require(np.isclose(curve.arc_length, float(entry["arc_length"])), "CURVE_ARC_LENGTH",
                 f"{reference_irc_id}: arc length differs")
        self._verify_identity(entry, curve)
        return IRCCurveBundle(curve, reference_irc_id, str(entry["method"]), self.bundle_sha256,
                              self.manifest.get("access_log_ref"))

    def load_all(self) -> list[IRCCurveBundle]:
        return [self.load(rid) for rid in self.reference_ids]
