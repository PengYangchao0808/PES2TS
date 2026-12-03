"""A0 cohort source with the corrected supervision overlay.

The sealed forward-view shards were exported with the pre-fix supervision
(direction→intent slot inverted; endpoint mask spec v1 applied as binary-only).
Rewriting 24 GB of shards is unnecessary: this source keeps the sealed shard
data as-is and overlays the corrected per-position `q_true/q_mask/y_endpoint/
endpoint_mask` from the rebuilt supervision prep cache
(``<cohort_manifest_dir>/supervision/``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pes2ts_v5.data.a0_shard_source import A0ShardCohortSource
from pes2ts_v5.data.dual_decoder_batches import FrameArrays


class A0CorrectedSupervisionSource(A0ShardCohortSource):
    """A0 cohort source with the supervision-prep overlay applied."""

    def __init__(self, manifest_path: str | Path, *, batch_graphs: int = 32,
                 verify: bool = True) -> None:
        super().__init__(manifest_path, batch_graphs=batch_graphs,
                         verify=verify)
        prep = self.directory / "supervision"
        self._prep: dict[str, Any] | None = None
        if (prep / "prep_meta.json").is_file():
            positions = getattr(self.store, "positions", None)
            if positions is None:
                raise RuntimeError(
                    "supervision overlay needs apposition-indexed store")
            self._prep = {
                "positions": np.asarray(positions, dtype=np.int64),
                "q_true": np.load(prep / "q_true.npy", mmap_mode="r"),
                "q_mask": np.load(prep / "q_mask.npy", mmap_mode="r"),
                "y_endpoint": np.load(prep / "y_endpoint.npy", mmap_mode="r"),
                "endpoint_mask": np.load(prep / "endpoint_mask.npy",
                                         mmap_mode="r"),
            }

    def _corrected(self, position: int) -> dict[str, Any] | None:
        if self._prep is None:
            return None
        positions = self._prep["positions"]
        index = int(np.searchsorted(positions, int(position)))
        if index >= positions.size or int(positions[index]) != int(position):
            return None
        return {
            "q_true": float(self._prep["q_true"][index]),
            "q_mask": bool(self._prep["q_mask"][index]),
            "y_endpoint": float(self._prep["y_endpoint"][index]),
            "endpoint_mask": bool(self._prep["endpoint_mask"][index]),
        }

    def _frame(self, position: int) -> FrameArrays:
        frame = super()._frame(int(position))
        corrected = self._corrected(int(position))
        if corrected is None:
            return frame
        supervision = dict(frame.supervision)
        supervision.update(corrected)
        return replace(frame, supervision=supervision)

    def identity(self) -> dict[str, str]:
        info = dict(super().identity())
        if self._prep is not None:
            info["supervision_overlay"] = "corrected_prep_v2"
        return info


__all__ = ["A0CorrectedSupervisionSource"]
