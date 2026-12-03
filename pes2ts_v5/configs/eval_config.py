"""Evaluation config + RP-RL config plumbing (split out of ``schema.py``)."""

from __future__ import annotations

from typing import Any

from pydantic import Field, field_validator

from pes2ts_v5.configs.base import _require_nonempty, _StrictModel

#: ``training.mode`` discriminator; ``sequence`` keeps the legacy engine path.
RP_MODES = ("sequence", "rp_rl")


class EvalConfig(_StrictModel):
    splits: list[str] = Field(default_factory=lambda: ["valid"])
    ood: list[str] = Field(default_factory=list)
    cpu_benchmark: bool = True

    @field_validator("splits", "ood")
    @classmethod
    def _known_splits(cls, value: list[str], info) -> list[str]:
        from pes2ts_v5.data.manifest import SPLIT_NAMES

        names = [_require_nonempty(name, f"evaluation.{info.field_name}[]")
                 for name in value]
        unknown = [name for name in names if name not in SPLIT_NAMES]
        if unknown:
            raise ValueError(
                f"unknown split(s) {unknown} in evaluation.{info.field_name}; "
                f"known={list(SPLIT_NAMES)}")
        if info.field_name == "splits" and not names:
            raise ValueError("evaluation.splits must not be empty")
        return names


def extract_rp_rl_extras(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Move RP-RL-only YAML keys out of the strict blocks (mutates ``payload``).

    For ``model.kind == "rp_rl"`` the experiment document carries keys the
    strict V5/V6 schemas must not see: top-level ``physics``/``campaign``, the
    RP-only keys inside ``data``/``model``/``training`` (e.g. the ``rl`` block)
    and the whole ``evaluation`` block (arms/budget/reports).  Keys not in a
    block's pydantic model are moved to ``extras[block]``; ``extras["rl"]`` is
    the ``training.rl`` mapping consumed by ``RPRunConfig.from_payload``.
    Returns ``None`` for non-RP documents (nothing is touched).
    """
    model = payload.get("model")
    if not isinstance(model, dict) or str(model.get("kind", "")).lower() != "rp_rl":
        return None
    extras: dict[str, Any] = {k: payload.pop(k) for k in ("physics", "campaign") if k in payload}
    extras["evaluation"] = payload.pop("evaluation", {})
    for block, model_cls in (("data", "DataConfig"), ("model", "ModelConfig"),
                             ("training", "TrainingConfig")):
        section = payload.get(block)
        if isinstance(section, dict):
            fields = _model_fields(block, model_cls)
            extras[block] = {k: section.pop(k) for k in list(section) if k not in fields}
    extras["rl"] = (payload.get("training") or {}).get("rl")  # stays on TrainingConfig too
    return extras


def _model_fields(block: str, name: str) -> frozenset[str]:
    if block == "model":
        from pes2ts_v5.configs.model_config import ModelConfig as cls
    else:
        from pes2ts_v5.configs import schema

        cls = getattr(schema, name)
    return frozenset(cls.model_fields)
