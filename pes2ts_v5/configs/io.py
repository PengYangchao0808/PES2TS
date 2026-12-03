"""Experiment-config YAML loader (split out of :mod:`pes2ts_v5.configs.schema`)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:  # pragma: no cover - typing only (schema re-exports this loader)
    from pes2ts_v5.configs.schema import ExperimentConfig

import yaml
from pydantic import ValidationError

from pes2ts_v5.configs.base import ConfigError


def _format_validation_error(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(x) for x in err.get('loc', ())) or '<root>'}: "
        f"{err.get('msg')}" for err in exc.errors())

def load_experiment_config(path: str | Path) -> "ExperimentConfig":
    config_path = Path(path)
    from pes2ts_v5.configs.schema import ExperimentConfig  # schema re-exports this loader

    try:
        raw = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise ConfigError(
            f"{config_path} must contain a YAML mapping, got {type(doc).__name__}")
    try:
        return ExperimentConfig.model_validate(dict(doc))
    except ValidationError as exc:
        raise ConfigError(
            f"invalid experiment config {config_path}: "
            f"{_format_validation_error(exc)}") from exc

def config_to_dict(cfg: "ExperimentConfig") -> dict[str, Any]:
    return cfg.model_dump(mode="json")

__all__ = ["_format_validation_error", "config_to_dict", "load_experiment_config"]
