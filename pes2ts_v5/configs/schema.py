
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from pes2ts_v5.configs.base import (
    DECODERS,
    GRAPH_PROVIDERS,
    HIDDEN_DIM_MAX,
    HIDDEN_DIM_MIN,
    MODEL_KINDS,
    QC_GROUPS,
    QC_SCHEMAS,
    TRACKS,
    ConfigError,
    _require_nonempty,
    _StrictModel,
)
from pes2ts_v5.configs.model_config import CoreConfig, HeadConfig, ModelConfig

SCHEMA_NAME = "pes2ts_v5_experiment_v1"
EXPERIMENT_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
SYNTHETIC_SPLIT_POLICIES = ("synthetic_fixture", "synthetic_fixture_v1")
DEFAULT_LOSS_COMPONENTS = (("move_huber", 1.0), ("process_ce", 0.5),
                           ("progress_huber", 0.2), ("trust_bce", 0.2))
DEFAULT_CALLBACKS = ("checkpoint_best", "cost_ledger", "provenance_ledger",
                     "log", "early_stop")

class DataConfig(_StrictModel):

    store_manifest: str
    split_policy: str
    splits: dict[str, str] | None = None
    max_frames: int | None = Field(default=None, ge=1)
    limit: int | None = Field(default=None, ge=1)
    frame_feat_dim: int | None = Field(default=None, ge=1, le=4096)
    static_feat_dim: int | None = Field(default=None, ge=1, le=4096)
    graph_provider: str = "synthetic"
    cohort_manifest: str | None = None
    qc_feature_manifest: str | None = None
    teacher_manifest: str | None = None

    @field_validator("store_manifest", "split_policy")
    @classmethod
    def _nonempty(cls, value: str, info) -> str:
        return _require_nonempty(value, info.field_name)

    @field_validator("graph_provider")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        text = _require_nonempty(value, "data.graph_provider").lower()
        if text not in GRAPH_PROVIDERS:
            raise ValueError(
                f"unknown data.graph_provider {text!r}; known={list(GRAPH_PROVIDERS)}")
        return text

    @field_validator("splits")
    @classmethod
    def _split_map(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        return {_require_nonempty(k, "data.splits key"):
                _require_nonempty(v, "data.splits value") for k, v in value.items()}

class LossComponent(_StrictModel):
    name: str
    weight: float = Field(ge=0.0)

    @field_validator("name")
    @classmethod
    def _known_loss(cls, value: str) -> str:
        from pes2ts_v5.losses.registry import LOSS_REGISTRY

        text = _require_nonempty(value, "loss.components[].name")
        if text not in LOSS_REGISTRY:
            raise ValueError(
                f"unknown loss component {text!r}; registered={sorted(LOSS_REGISTRY)}")
        return text

class LossConfig(_StrictModel):
    lambda_rank: float = Field(default=0.5, ge=0.0, le=1.0)
    rank_margin: float = Field(default=0.1, gt=0.0, le=1.0)
    rank_pairs_source: Literal["curve_id", "group_key"] = "curve_id"
    rank_extra_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    move_dead_zone_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    components: list[LossComponent] = Field(
        default_factory=lambda: [LossComponent(name=n, weight=w)
                                 for n, w in DEFAULT_LOSS_COMPONENTS])

    @model_validator(mode="after")
    def _unique_names(self) -> "LossConfig":
        names = [c.name for c in self.components]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate loss component names: {names}")
        if not names:
            raise ValueError("loss.components must not be empty")
        return self

class OptimizerConfig(_StrictModel):
    name: Literal["adamw", "adam", "sgd"] = "adamw"
    lr: float | None = Field(default=None, gt=0.0)
    weight_decay: float | None = Field(default=None, ge=0.0)

class TrainingConfig(_StrictModel):

    epochs: int = Field(default=1, ge=1, le=100_000)
    batch_size: int = Field(default=8, ge=1, le=4096)
    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    grad_clip: float = Field(default=1.0, ge=0.0)
    grad_accum: int = Field(default=1, ge=1, le=4096)
    patience: int = Field(default=3, ge=0)
    amp: bool = False
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    callbacks: list[str] = Field(default_factory=lambda: list(DEFAULT_CALLBACKS))
    device: str = "auto"
    cpu_threads: int = Field(default=1, ge=0)
    max_updates: int | None = Field(default=None, ge=1, le=10_000_000)
    warmup_updates: int | None = Field(default=None, ge=0, le=1_000_000)
    val_every_updates: int | None = Field(default=None, ge=1, le=1_000_000)
    checkpoint_every_updates: int | None = Field(default=None, ge=1, le=1_000_000)
    endpoint_pos_weight: str | float = "auto"
    endpoint_label_smoothing: float = Field(default=0.0, ge=0.0, le=0.05)
    checkpoint_metric: Literal["val_loss", "brier_composite"] = "val_loss"
    checkpoint_subset: str | None = None
    checkpoint_eval_frames: int = Field(default=2048, ge=64, le=8192)
    mask_aware_metrics: bool = False
    batch_sampling: Literal["random32", "curve_coherent"] = "random32"
    curves_per_batch: int = Field(default=8, ge=1, le=32)
    frames_per_curve: int = Field(default=4, ge=1, le=8)
    # v2.1 rank warm-up / activation loss-magnitude probe (None = legacy mode,
    # rank term active from update 1 with the configured lambda_rank).
    rank_warmup_updates: int | None = Field(default=None, ge=0, le=10_000_000)
    rank_probe_updates: int = Field(default=32, ge=1, le=1024)
    rank_loss_ratio_target: float = Field(default=0.10, gt=0.0, le=10.0)
    rank_loss_ratio_min: float = Field(default=0.05, ge=0.0, le=10.0)
    rank_loss_ratio_max: float = Field(default=0.30, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _schedule_consistency(self) -> "TrainingConfig":
        update_fields = (self.max_updates, self.warmup_updates,
                         self.val_every_updates, self.checkpoint_every_updates)
        if any(v is not None for v in update_fields):
            if self.max_updates is None:
                raise ValueError(
                    "training.max_updates is required when any update-schedule "
                    "field is set")
            if (self.warmup_updates is not None
                    and self.warmup_updates > self.max_updates):
                raise ValueError(
                    "training.warmup_updates must be <= training.max_updates")
        return self

    @field_validator("callbacks")
    @classmethod
    def _known_callbacks(cls, value: list[str]) -> list[str]:
        from pes2ts_v5.training.callbacks import resolve_callback_name

        names = [_require_nonempty(name, "training.callbacks[]") for name in value]
        for name in names:
            try:
                resolve_callback_name(name)
            except KeyError as exc:
                raise ValueError(str(exc)) from exc
        return names

    @field_validator("device")
    @classmethod
    def _device(cls, value: str) -> str:
        import torch

        text = _require_nonempty(value, "training.device").lower()
        if text == "auto":
            return text
        try:
            torch.device(text)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"invalid training.device {text!r}: {exc}") from exc
        return text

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

class ExperimentConfig(_StrictModel):

    experiment_id: str
    seed: int = Field(default=17, ge=0, le=2 ** 31 - 1)
    data: DataConfig
    model: ModelConfig
    loss: LossConfig = Field(default_factory=LossConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvalConfig = Field(default_factory=EvalConfig)

    @field_validator("experiment_id")
    @classmethod
    def _experiment_id(cls, value: str) -> str:
        text = _require_nonempty(value, "experiment_id")
        if not re.match(EXPERIMENT_ID_PATTERN, text):
            raise ValueError(
                "experiment_id must match "
                f"{EXPERIMENT_ID_PATTERN} (letters/digits start, then "
                "letters/digits/._-, max 64 chars)")
        return text

    def is_synthetic(self) -> bool:
        return self.data.split_policy.strip().lower() in SYNTHETIC_SPLIT_POLICIES

def _format_validation_error(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(x) for x in err.get('loc', ())) or '<root>'}: "
        f"{err.get('msg')}" for err in exc.errors())

def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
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

def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    return cfg.model_dump(mode="json")

_V2_DEFAULTS: dict[str, dict[str, object]] = {
    "training": {
        "endpoint_pos_weight": "auto",
        "endpoint_label_smoothing": 0.0,
        "checkpoint_metric": "val_loss",
        "checkpoint_subset": None,
        "checkpoint_eval_frames": 2048,
        "mask_aware_metrics": False,
        "batch_sampling": "random32",
        "curves_per_batch": 8,
        "frames_per_curve": 4,
        "rank_warmup_updates": None,
        "rank_probe_updates": 32,
        "rank_loss_ratio_target": 0.10,
        "rank_loss_ratio_min": 0.05,
        "rank_loss_ratio_max": 0.30,
    },
    "model": {
        "endpoint_calibration": "none",
        "endpoint_head": "shared",
        "endpoint_head_detach": True,
        "qc_gate": "none",
        "qc_gate_stats": None,
    },
    "loss": {
        "lambda_rank": 0.5,
        "rank_margin": 0.1,
        "rank_pairs_source": "curve_id",
        "rank_extra_weight": 0.0,
        "move_dead_zone_weight": 0.0,
    },
}

def _hash_payload(cfg: ExperimentConfig) -> dict[str, Any]:
    payload = config_to_dict(cfg)
    for section, defaults in _V2_DEFAULTS.items():
        block = payload.get(section)
        if not isinstance(block, dict):
            continue
        for key, default in defaults.items():
            if block.get(key) == default:
                block.pop(key, None)
    # qc_energy_reference is determined by qc_schema; drop it when equal to the
    # schema default so frozen v2/v2.1 config hashes stay stable.
    model_block = payload.get("model")
    if isinstance(model_block, dict) and "qc_energy_reference" in model_block:
        from pes2ts_v5.models.dual_decoder.contracts import QC_ENERGY_REFERENCE_BY_SCHEMA
        declared = QC_ENERGY_REFERENCE_BY_SCHEMA.get(
            str(model_block.get("qc_schema", "none")), "x0")
        if model_block["qc_energy_reference"] == declared:
            model_block.pop("qc_energy_reference")
    return payload

def config_hash(cfg: ExperimentConfig) -> str:
    canonical = json.dumps(_hash_payload(cfg), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=False,
                           allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

__all__ = [
    "DEFAULT_CALLBACKS",
    "DEFAULT_LOSS_COMPONENTS",
    "DECODERS",
    "EXPERIMENT_ID_PATTERN",
    "GRAPH_PROVIDERS",
    "HIDDEN_DIM_MAX",
    "HIDDEN_DIM_MIN",
    "MODEL_KINDS",
    "QC_GROUPS",
    "QC_SCHEMAS",
    "SCHEMA_NAME",
    "SYNTHETIC_SPLIT_POLICIES",
    "TRACKS",
    "ConfigError",
    "CoreConfig",
    "DataConfig",
    "EvalConfig",
    "ExperimentConfig",
    "HeadConfig",
    "LossComponent",
    "LossConfig",
    "ModelConfig",
    "OptimizerConfig",
    "TrainingConfig",
    "_hash_payload",
    "config_hash",
    "config_to_dict",
    "load_experiment_config",
]
