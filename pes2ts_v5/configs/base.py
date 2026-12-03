"""Shared pydantic base + constants for the experiment-config contract.

Split out of :mod:`pes2ts_v5.configs.schema` (350-line gate).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

HIDDEN_DIM_MIN, HIDDEN_DIM_MAX = 16, 1024
#: ``data.graph_provider`` values the V6.1 dual-decoder path understands.
GRAPH_PROVIDERS = ("synthetic", "cohort")
#: ``model.kind`` discriminator; omitted means the original sequence path.
MODEL_KINDS = ("sequence", "dual_decoder", "rp_rl")
TRACKS = ("move", "process")
DECODERS = ("M0", "M1", "M2", "M3", "P0", "P1", "P2", "P3", "P4")
QC_SCHEMAS = ("none", "eg11", "eg11_es")   # eg11_es = start-referenced E + ALIGN (V6.1 arm B)
QC_GROUPS = ("E", "Fp", "Fk", "Fe", "ALIGN")


class ConfigError(ValueError):
    """Raised for any unreadable / invalid experiment config document."""


class _StrictModel(BaseModel):
    """Base: reject unknown keys and NaN/Inf values."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _require_nonempty(value: str, field_name: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must be a non-empty string")
    return text
