"""Offline QC input view (eg11: E/Fp/Fk/Fe) and its exact-zero masking.

Split out of :mod:`pes2ts_v5.models.dual_decoder.contracts` to keep every
active file under the 350-line governance gate; the public names are
re-exported from ``contracts`` so imports stay stable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pes2ts_v5.models.dual_decoder.records import (
    MOVE_QC_DIM,
    MOVE_QC_GROUPS,
    PROCESS_GRAPH_QC_DIM,
    PROCESS_PAIR_QC_DIM,
    QC_GROUPS_ALL,
    QC_SCHEMAS,
    DualDecoderError,
    process_graph_qc_dim,
    qc_groups_for_schema,
)


@dataclass(frozen=True, slots=True)
class DecoderQCInputsV1:
    """Offline QC sidecar view (eg11: E/Fp/Fk/Fe only).

    Both tracks are carried in ONE object but never mixed: the model passes
    only ``move_*`` to M1 and only ``process_*`` to P3.  Column order is fixed
    (design §4) and masks are per-channel; a disabled group is ``False``
    everywhere and the value is zeroed before use.
    """

    move_qc: torch.Tensor            # [K, 12] fp32
    move_mask: torch.Tensor          # [K, 12] bool
    process_graph_qc: torch.Tensor   # [G, 1] fp32
    process_graph_mask: torch.Tensor  # [G, 1] bool
    process_pair_qc: torch.Tensor    # [M, 1] fp32
    process_pair_mask: torch.Tensor  # [M, 1] bool
    qc_schema: str = "eg11"
    qc_groups: tuple[str, ...] = ()

    @classmethod
    def zeros(cls, *, n_graphs: int, n_keys: int, n_pairs: int,
              qc_groups: tuple[str, ...] = (), qc_schema: str = "eg11"
              ) -> "DecoderQCInputsV1":
        return cls(
            move_qc=torch.zeros(n_keys, MOVE_QC_DIM),
            move_mask=torch.zeros(n_keys, MOVE_QC_DIM, dtype=torch.bool),
            process_graph_qc=torch.zeros(n_graphs, PROCESS_GRAPH_QC_DIM),
            process_graph_mask=torch.zeros(
                n_graphs, PROCESS_GRAPH_QC_DIM, dtype=torch.bool),
            process_pair_qc=torch.zeros(n_pairs, PROCESS_PAIR_QC_DIM),
            process_pair_mask=torch.zeros(
                n_pairs, PROCESS_PAIR_QC_DIM, dtype=torch.bool),
            qc_schema=str(qc_schema), qc_groups=tuple(qc_groups))

    def validate(self) -> None:
        """Shape/dtype/schema audit (typed refusal, never silent)."""
        if self.qc_schema not in QC_SCHEMAS:
            raise DualDecoderError(
                "V661_QC_SCHEMA",
                f"qc_schema must be one of {list(QC_SCHEMAS)}, got "
                f"{self.qc_schema!r}")
        allowed_groups = qc_groups_for_schema(self.qc_schema)
        unknown = [g for g in self.qc_groups if g not in QC_GROUPS_ALL]
        if unknown:
            raise DualDecoderError(
                "V661_QC_GROUP",
                f"unknown QC group(s) {unknown}; matrix eg11 allows "
                f"{list(QC_GROUPS_ALL)}")
        if self.qc_schema not in QC_SCHEMAS:
            raise DualDecoderError(
                "V661_QC_SCHEMA", f"qc_schema {self.qc_schema!r} not in {list(QC_SCHEMAS)}")
        graph_width = process_graph_qc_dim(self.qc_schema)
        not_in_schema = [g for g in self.qc_groups if g not in allowed_groups]
        if not_in_schema:
            raise DualDecoderError(
                "V661_QC_GROUP",
                f"group(s) {not_in_schema} not valid for qc_schema={self.qc_schema!r} "
                f"(allowed {list(allowed_groups)}; ALIGN needs eg11_es)")
        for value, mask, width, name in (
                (self.move_qc, self.move_mask, MOVE_QC_DIM, "move"),
                (self.process_graph_qc, self.process_graph_mask,
                 graph_width, "process_graph"),
                (self.process_pair_qc, self.process_pair_mask,
                 PROCESS_PAIR_QC_DIM, "process_pair")):
            if value.ndim != 2 or int(value.shape[1]) != width:
                raise DualDecoderError(
                    "V661_QC_SHAPE",
                    f"{name}_qc must be [n,{width}], got {list(value.shape)}")
            if tuple(mask.shape) != tuple(value.shape):
                raise DualDecoderError(
                    "V661_QC_MASK_SHAPE",
                    f"{name}_mask {list(mask.shape)} != {name}_qc "
                    f"{list(value.shape)}")
            if value.dtype != torch.float32 or mask.dtype != torch.bool:
                raise DualDecoderError(
                    "V661_QC_DTYPE",
                    f"{name} needs fp32 values + bool mask, got "
                    f"{value.dtype}/{mask.dtype}")
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise DualDecoderError(
                    "V661_QC_NONFINITE", f"{name}_qc contains non-finite values")


def group_switch_mask(n_rows: int, groups: tuple[str, ...],
                      device: torch.device | None = None) -> torch.Tensor:
    """``[n_rows,12]`` bool: True on enabled MOVE QC columns."""
    switch = torch.zeros(n_rows, MOVE_QC_DIM, dtype=torch.bool,
                         device=device)
    for name in groups:
        if name not in MOVE_QC_GROUPS:      # graph-only groups (ALIGN) have no MOVE column
            continue
        start, stop = MOVE_QC_GROUPS[name]
        switch[:, start:stop] = True
    return switch


def masked_qc(value: torch.Tensor, mask: torch.Tensor,
              enabled: torch.Tensor | None = None) -> torch.Tensor:
    """Return ``value`` where ``mask & enabled`` else exact zero."""
    keep = mask.to(torch.bool)
    if enabled is not None:
        keep = keep & enabled
    return torch.where(keep, value, torch.zeros_like(value))
