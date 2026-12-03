"""A0 cohort source with the W1 MOVE-teacher overlay.

Extends the corrected-supervision source with W1's teacher sidecar (layout
documented by W1): per A0 row, ``y_teacher [K,3]`` (masked slots exact 0),
``pair_edit [M]`` (= slot ``event_delta_b``), key/pair offsets identical to the
stage-2 restricted offsets, plus ``frame_available``.  The frozen MOVE loss has
only a frame-level gate, so ``label_status`` becomes ``ok`` for available
frames and ``masked`` otherwise; slots/masks are carried for audit.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from pes2ts_v5.data.a0_supervision_source import (
    A0CorrectedSupervisionSource,
)
from pes2ts_v5.data.dual_decoder_batches import FrameArrays

TEACHER_FILES = (
    "positions", "y_teacher_offsets", "y_teacher", "mask_y_teacher",
    "pair_edit_offsets", "pair_edit", "mask_pair_edit", "frame_available")


class A0TeacherSource(A0CorrectedSupervisionSource):
    """A0 cohort source with real MOVE teacher labels when the sidecar exists."""

    def __init__(self, manifest_path: str | Path, *, batch_graphs: int = 32,
                 verify: bool = True, teacher_dir: str | Path | None = None
                 ) -> None:
        super().__init__(manifest_path, batch_graphs=batch_graphs,
                         verify=verify)
        directory = Path(str(teacher_dir)).parent if teacher_dir else None
        base = Path(teacher_dir) if teacher_dir else None
        if base is not None and base.name == "manifest.json":
            base = base.parent
        if base is None or not (base / "frame_available.npy").is_file():
            self.teacher = None
            return
        self.teacher = {
            name: np.load(base / f"{name}.npy", mmap_mode="r")
            for name in TEACHER_FILES}
        self.teacher_dir = base
        self.teacher_manifest = {}
        manifest_path = base / "manifest.json"
        if manifest_path.is_file():
            self.teacher_manifest = json.loads(
                manifest_path.read_text(encoding="utf-8"))
        self._teacher_positions = self.teacher["positions"]
        del directory

    def _teacher_row(self, position: int) -> int | None:
        if self.teacher is None:
            return None
        positions = self._teacher_positions
        index = int(np.searchsorted(positions, int(position)))
        if index >= positions.size or int(positions[index]) != int(position):
            return None
        return index

    def _frame(self, position: int) -> FrameArrays:
        frame = super()._frame(int(position))
        if self.teacher is None:
            return frame
        row = self._teacher_row(int(position))
        if row is None:
            return frame
        mask = bool(self.teacher["frame_available"][row])
        supervision = dict(frame.supervision)
        if mask:
            k_lo = int(self.teacher["y_teacher_offsets"][row])
            k_hi = int(self.teacher["y_teacher_offsets"][row + 1])
            e_lo = int(self.teacher["pair_edit_offsets"][row])
            e_hi = int(self.teacher["pair_edit_offsets"][row + 1])
            y = np.array(self.teacher["y_teacher"][k_lo:k_hi],
                         dtype=np.float32)
            y_mask = np.asarray(self.teacher["mask_y_teacher"][k_lo:k_hi],
                                dtype=bool)
            pair_edit = np.array(self.teacher["pair_edit"][e_lo:e_hi],
                                 dtype=np.float32)
            pair_mask = np.asarray(
                self.teacher["mask_pair_edit"][e_lo:e_hi], dtype=bool)
            # mask false -> exact zero (frame_available false handled above)
            y[~y_mask] = 0.0
            pair_edit[~pair_mask] = 0.0
            supervision["y_teacher"] = y
            supervision["pair_edit"] = pair_edit
        supervision["teacher_available"] = mask
        status = "ok" if mask else "masked"
        return replace(frame, supervision=supervision, label_status=status)

    def identity(self) -> dict[str, str]:
        info = dict(super().identity())
        if self.teacher is not None:
            info["teacher_dir"] = str(self.teacher_dir)
            info["teacher_manifest_sha256"] = str(
                self.teacher_manifest.get("manifest_sha256", ""))
            info["teacher_coverage"] = str(
                self.teacher_manifest.get("coverage", ""))
        return info


__all__ = ["A0TeacherSource", "TEACHER_FILES"]
