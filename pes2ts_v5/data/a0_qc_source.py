"""A0 shard-cohort source with the stage-2 eg11 QC view attached."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from pes2ts_v5.data.a0_teacher_source import A0TeacherSource
from pes2ts_v5.data.dual_decoder_batches import FrameArrays
from pes2ts_v5.data.qc_features import QC_GROUP_CANON, QCFeatureStore
from pes2ts_v5.models.dual_decoder.contracts import DualDecoderError


class A0QCShardCohortSource(A0TeacherSource):
    """Same cohort/sampling as A0, plus the pinned eg11 QC per frame."""

    def __init__(self, manifest_path: str | Path, *,
                 qc_feature_manifest: str | Path,
                 qc_groups: tuple[str, ...] | list[str],
                 qc_schema: str = "eg11", qc_seed: int | None = None,
                 qc_energy_reference: str = "x0",
                 teacher_dir: str | Path | None = None,
                 batch_graphs: int = 32, verify: bool = True) -> None:
        super().__init__(manifest_path, batch_graphs=batch_graphs,
                         verify=verify, teacher_dir=teacher_dir)
        self.qc_groups = tuple(
            QC_GROUP_CANON.get(str(name).upper(), str(name))
            for name in qc_groups)
        self.qc_schema = str(qc_schema)
        self.qc_energy_reference = str(qc_energy_reference)
        if not self.qc_groups:
            self.qc_store = None
        elif not qc_feature_manifest:
            raise DualDecoderError(
                "V661_QC_MANIFEST",
                "qc_groups requested but data.qc_feature_manifest is null")
        else:
            path = Path(str(qc_feature_manifest))
            self.qc_store = QCFeatureStore(
                path.parent if path.name == "feature_manifest.json"
                else path, seed=int(qc_seed if qc_seed is not None
                                   else self.seed),
                energy_reference=self.qc_energy_reference,
                qc_schema=self.qc_schema)

    def _frame(self, position: int) -> FrameArrays:
        frame = super()._frame(int(position))
        if self.qc_store is None:
            return frame
        qc = self.qc_store.build_qc(
            int(position),
            key_index=frame.forward_view["key_index"],
            pair_index=frame.supervision["pair_index"],
            qc_groups=self.qc_groups, qc_schema=self.qc_schema)
        return replace(frame, qc=qc)

    def identity(self) -> dict[str, str]:
        info = dict(super().identity())
        info.update({"qc_schema": self.qc_schema,
                    "qc_energy_reference": self.qc_energy_reference,
                     "qc_groups": ",".join(self.qc_groups)})
        if self.qc_store is not None:
            info.update(self.qc_store.identity())
        return info


__all__ = ["A0QCShardCohortSource"]
