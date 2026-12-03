
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pes2ts_v5.models.dual_decoder.contracts import DualDecoderError

M1_COLUMNS: tuple[str, ...] = (
    "E", "Fp", "Fk_norm", "Fk_ch1", "Fk_ch2", "Fk_ch3", "Fk_ch4", "Fk_ch5",
    "Fk_ch6", "Fk_ch7", "Fk_ch0", "Fe")
SCHEMA = "v61_qc_gate_stats_v1"
SCHEMAS = (SCHEMA, "v61_qc_gate_stats_estart_v1")   # estart: + p3_graph_ALIGN, energy_reference=start

class QCStatsError(DualDecoderError):
    pass

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_qc_gate_stats(path: str | Path, *, seed: int | None = None
                       ) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise QCStatsError("QC_GATE_STATS_MISSING", f"{target} missing")
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QCStatsError("QC_GATE_STATS_SCHEMA", f"{target}: {exc}") from exc
    if not isinstance(doc, Mapping) or doc.get("schema") not in SCHEMAS:
        raise QCStatsError("QC_GATE_STATS_SCHEMA",
                           f"{target}: schema {doc.get('schema') if isinstance(doc, Mapping) else None!r} not in {list(SCHEMAS)}")
    if doc.get("no_eval_leak") is not True:
        raise QCStatsError("QC_GATE_STATS_LEAK",
                           f"{target}: no_eval_leak is not true")
    if seed is not None and int(doc.get("seed", -1)) != int(seed):
        raise QCStatsError("QC_GATE_STATS_SEED",
                           f"{target}: seed {doc.get('seed')} != {seed}")
    m1 = doc.get("m1_move_qc")
    if not isinstance(m1, Mapping):
        raise QCStatsError("QC_GATE_STATS_SCHEMA", "m1_move_qc missing")
    mean = list(m1.get("mean", []))
    std = list(m1.get("std", []))
    n = list(m1.get("n", []))
    columns = list(m1.get("columns", []))
    if len(mean) != 12 or len(std) != 12 or len(n) != 12:
        raise QCStatsError("QC_GATE_STATS_SHAPE",
                           "m1_move_qc mean/std/n must be length 12")
    if columns and tuple(columns) != M1_COLUMNS:
        raise QCStatsError("QC_GATE_STATS_COLUMNS",
                           f"m1 columns {columns} != {list(M1_COLUMNS)}")
    out = {
        "path": str(target),
        "sha256": _sha256(target),
        "seed": int(doc.get("seed", 17)),
        "m1_mean": torch.tensor(mean, dtype=torch.float32),
        "m1_std": torch.tensor(
            [max(float(v), 1e-8) for v in std], dtype=torch.float32),
        "m1_n": n,
        "p3_graph_E": dict(doc.get("p3_graph_E", {})),
        "p3_pair_Fp": dict(doc.get("p3_pair_Fp", {})),
        "p3_graph_ALIGN": dict(doc.get("p3_graph_ALIGN", {})),
        "no_eval_leak": True,
    }
    for key in ("p3_graph_E", "p3_pair_Fp", "p3_graph_ALIGN"):
        block = out[key]
        if (key != "p3_graph_ALIGN" or block) and ("mean" not in block or "std" not in block):
            raise QCStatsError("QC_GATE_STATS_SHAPE", f"{key} missing mean/std")
    out["energy_reference"] = str(doc.get("energy_reference", "x0"))
    return out


def require_energy_reference(stats: Mapping[str, Any], expected: str) -> None:
    """Fail-closed: gate stats must have been fitted on the configured E reference."""
    got = str(stats.get("energy_reference", "x0"))
    if got != str(expected):
        raise QCStatsError(
            "QC_GATE_STATS_ENERGY_REFERENCE",
            f"gate stats energy_reference={got!r} but config requires {expected!r}")

def gate_move_qc(qc: torch.Tensor, mask: torch.Tensor,
                 stats: Mapping[str, Any], gains: torch.Tensor,
                 enabled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = stats["m1_mean"].to(qc.device, qc.dtype)
    std = stats["m1_std"].to(qc.device, qc.dtype)
    normalised = (qc - mean) / std
    gated = normalised * gains.to(qc.device, qc.dtype)
    keep = mask.to(qc.device, torch.bool) & enabled.to(qc.device, torch.bool)
    return gated, keep

def gate_p3_e(value: torch.Tensor, mask: torch.Tensor,
              stats: Mapping[str, Any], gain: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor]:
    mean = float(stats["p3_graph_E"].get("mean", 0.0))
    std = max(float(stats["p3_graph_E"].get("std", 1.0)), 1e-8)
    value = (value - mean) / std * gain.to(value.device, value.dtype)
    keep = mask.to(value.device, torch.bool)
    return torch.where(keep, value, torch.zeros_like(value)), keep

def gate_p3_fp(value: torch.Tensor, mask: torch.Tensor,
               stats: Mapping[str, Any], gain: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
    mean = float(stats["p3_pair_Fp"].get("mean", 0.0))
    std = max(float(stats["p3_pair_Fp"].get("std", 1.0)), 1e-8)
    value = (value - mean) / std * gain.to(value.device, value.dtype)
    keep = mask.to(value.device, torch.bool)
    return torch.where(keep, value, torch.zeros_like(value)), keep


def gate_p3_align(value: torch.Tensor, mask: torch.Tensor,
                  stats: Mapping[str, Any], gain: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """z-score gate for the graph-level ALIGN column (eg11_es, graph QC column 1)."""
    block = stats.get("p3_graph_ALIGN") or {}
    mean = float(block.get("mean", 0.0))
    std = max(float(block.get("std", 1.0)), 1e-8)
    value = (value - mean) / std * gain.to(value.device, value.dtype)
    keep = mask.to(value.device, torch.bool)
    return torch.where(keep, value, torch.zeros_like(value)), keep


__all__ = ["M1_COLUMNS", "QCStatsError", "SCHEMA", "gate_move_qc", "gate_p3_e",
           "gate_p3_fp", "gate_p3_align", "load_qc_gate_stats",
           "require_energy_reference"]
