
from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from pes2ts_v5.configs.base import (
    DECODERS,
    HIDDEN_DIM_MAX,
    HIDDEN_DIM_MIN,
    MODEL_KINDS,
    QC_SCHEMAS,
    TRACKS,
    _require_nonempty,
    _StrictModel,
)
from pes2ts_v5.models.dual_decoder.contracts import (
    QC_ENERGY_REFERENCE_BY_SCHEMA,
    QC_GROUPS_ALL,
    qc_groups_for_schema,
)


class CoreConfig(_StrictModel):

    name: str
    hidden_dim: int | Literal["auto"] = "auto"
    layers: int = Field(default=2, ge=1, le=12)
    dropout: float = Field(default=0.0, ge=0.0, le=0.9)
    param_budget: int = Field(default=100_000, ge=16, le=100_000_000)

    @field_validator("name")
    @classmethod
    def _known_core(cls, value: str) -> str:
        from pes2ts_v5.models.registry import CORE_REGISTRY, resolve_core_name

        text = _require_nonempty(value, "model.core.name")
        try:
            resolve_core_name(text)
        except KeyError as exc:
            raise ValueError(
                f"unknown core {text!r}; canonical={sorted(CORE_REGISTRY)}") from exc
        return text

    @field_validator("hidden_dim")
    @classmethod
    def _hidden_dim_range(cls, value: int | str) -> int | str:
        if isinstance(value, str):
            if value != "auto":
                raise ValueError("model.core.hidden_dim must be an int or 'auto'")
            return value
        if not HIDDEN_DIM_MIN <= int(value) <= HIDDEN_DIM_MAX:
            raise ValueError(
                f"model.core.hidden_dim must be in [{HIDDEN_DIM_MIN}, "
                f"{HIDDEN_DIM_MAX}] or 'auto', got {value}")
        return int(value)

class HeadConfig(_StrictModel):

    name: str = "multi_head"
    q_dim: int = Field(default=3, ge=1, le=32)
    process_classes: int = Field(default=3, ge=2, le=64)
    dropout: float = Field(default=0.0, ge=0.0, le=0.9)

    @field_validator("name")
    @classmethod
    def _known_head(cls, value: str) -> str:
        from pes2ts_v5.models.registry import HEAD_REGISTRY

        text = _require_nonempty(value, "model.head.name")
        if text not in HEAD_REGISTRY:
            raise ValueError(f"unknown head {text!r}; registered={sorted(HEAD_REGISTRY)}")
        return text

class ModelConfig(_StrictModel):

    kind: str = "sequence"
    encoder: str = "descriptor"
    core: CoreConfig | None = None
    head: HeadConfig = Field(default_factory=HeadConfig)
    track: str | None = None
    decoder: str | None = None
    encoder_checkpoint: str | None = None
    encoder_expected_sha256: str | None = None
    encoder_checkpoint_origin: str = "new_version_a0_pretrain"
    move_checkpoint: str | None = None
    process_checkpoint: str | None = None
    qc_schema: str = "none"
    qc_groups: list[str] = Field(default_factory=list)
    #: Energy zero-point of the E QC column: ``x0`` (historical eg11; online-illegal)
    #: or ``start`` (eg11_es; E_now - E_start).  Must match the schema's declaration.
    qc_energy_reference: Literal["x0", "start"] = "x0"
    endpoint_calibration: Literal["none", "affine"] = "none"
    endpoint_head: Literal["shared", "decoupled"] = "shared"
    endpoint_head_detach: bool = True
    qc_gate: Literal["none", "zscore"] = "none"
    qc_gate_stats: str | None = None

    @field_validator("kind")
    @classmethod
    def _known_kind(cls, value: str) -> str:
        text = _require_nonempty(value, "model.kind").lower()
        if text not in MODEL_KINDS:
            raise ValueError(
                f"unknown model.kind {text!r}; known={list(MODEL_KINDS)}")
        return text

    @field_validator("encoder")
    @classmethod
    def _known_encoder(cls, value: str) -> str:
        from pes2ts_v5.models.registry import ENCODER_REGISTRY

        text = _require_nonempty(value, "model.encoder").lower()
        if text not in ENCODER_REGISTRY:
            raise ValueError(
                f"unknown encoder {text!r}; registered={sorted(ENCODER_REGISTRY)}")
        return text

    @field_validator("track")
    @classmethod
    def _known_track(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = _require_nonempty(value, "model.track").lower()
        if text not in TRACKS:
            raise ValueError(f"model.track must be one of {list(TRACKS)}")
        return text

    @field_validator("decoder")
    @classmethod
    def _known_decoder(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = _require_nonempty(value, "model.decoder").upper()
        if text not in DECODERS:
            raise ValueError(f"model.decoder must be one of {list(DECODERS)}")
        return text

    @field_validator("qc_schema")
    @classmethod
    def _known_qc_schema(cls, value: str) -> str:
        text = _require_nonempty(value, "model.qc_schema").lower()
        if text not in QC_SCHEMAS:
            raise ValueError(
                f"model.qc_schema must be one of {list(QC_SCHEMAS)}")
        return text

    @field_validator("qc_groups")
    @classmethod
    def _known_qc_groups(cls, value: list[str]) -> list[str]:
        canonical = {name.upper(): name for name in QC_GROUPS_ALL}
        names: list[str] = []
        for raw in value:
            text = _require_nonempty(raw, "model.qc_groups[]")
            if text.upper() not in canonical:
                raise ValueError(
                    f"unknown model.qc_groups {[text]}; known={list(QC_GROUPS_ALL)}")
            names.append(canonical[text.upper()])
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate model.qc_groups {names}")
        return names

    @field_validator("encoder_checkpoint_origin")
    @classmethod
    def _known_origin(cls, value: str) -> str:
        allowed = ("historical", "new_version_a0_pretrain",
                   "re_derived_reference")
        text = _require_nonempty(value, "model.encoder_checkpoint_origin")
        if text not in allowed:
            raise ValueError(
                f"model.encoder_checkpoint_origin must be one of {list(allowed)}")
        return text

    @field_validator("encoder_expected_sha256")
    @classmethod
    def _sha(cls, value: str | None) -> str | None:
        if value is None or not str(value).strip():
            return None
        text = str(value).strip().lower()
        if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
            raise ValueError(
                "model.encoder_expected_sha256 must be a 64-hex digest")
        return text

    @model_validator(mode="after")
    def _kind_contract(self) -> "ModelConfig":
        if self.kind == "sequence":
            if self.core is None:
                raise ValueError("model.core is required for kind='sequence'")
            if self.track is not None or self.decoder is not None:
                raise ValueError(
                    "model.track/decoder belong to kind='dual_decoder'")
            if self.qc_schema != "none" or self.qc_groups:
                raise ValueError(
                    "model.qc_schema/qc_groups belong to kind='dual_decoder'")
            return self
        if self.kind == "rp_rl":
            # V7.0 RP-RL: the engine config lives in training.rl (RPRunConfig);
            # no sequence core / dual-decoder track here.
            if self.track is not None or self.decoder is not None:
                raise ValueError("model.track/decoder belong to kind='dual_decoder'")
            return self
        if self.core is not None:
            raise ValueError(
                "model.core is a sequence-path field; omit it for "
                "kind='dual_decoder'")
        if self.track is None or self.decoder is None:
            raise ValueError(
                "kind='dual_decoder' requires model.track and model.decoder")
        expected_prefix = "M" if self.track == "move" else "P"
        if not str(self.decoder).startswith(expected_prefix):
            raise ValueError(
                f"decoder {self.decoder!r} does not belong to track "
                f"{self.track!r}")
        if self.qc_schema == "none" and self.qc_groups:
            raise ValueError(
                "model.qc_groups must be empty when model.qc_schema='none' "
                "(historical parity mode)")
        declared = QC_ENERGY_REFERENCE_BY_SCHEMA.get(self.qc_schema)
        if declared is not None and self.qc_energy_reference != declared:
            # Fail-closed: the x0 and start references must never co-exist.
            raise ValueError(
                f"model.qc_energy_reference={self.qc_energy_reference!r} but "
                f"qc_schema={self.qc_schema!r} declares {declared!r}")
        not_in_schema = [g for g in self.qc_groups
                         if g not in qc_groups_for_schema(self.qc_schema)]
        if not_in_schema:
            raise ValueError(
                f"model.qc_groups {not_in_schema} not valid for "
                f"qc_schema={self.qc_schema!r} (ALIGN requires eg11_es)")
        return self
