"""A0 (V5.4.2) encoder, strict loader and the shared A0 heads.

Ported from the frozen V5.4.3 sources at ``frozen/v4-v54-history`` @
``8e956463``: ``pes2ts_core/pesn/models/v543/coarse_encoder.py`` plus its
minimal A0 geometry seam (``v542/backbone_a0.py`` ``StarEGNNV3``,
``v542/decoder.py::DirectMoveDecoder`` and
``key_atom_heads_v3.py::{ProgressHeadV3,EndpointHeadV53MP,
ReactionProcessHeadV53MP}``).  The math is reproduced op-for-op so a
``qc=None`` forward matches the historical A0 numerics; the frozen tree is
never imported (arch_guard G3).

Strict loading (design §4 / hard override): the historical payloads are the
43-key legacy joint dict and the 45-key V542 A0 joint dict.  Both are loaded
with ``load_state_dict(..., strict=True)`` after an explicit, verified mapping
— ``strict=False`` does not exist in this module.  A missing checkpoint can be
replaced by a deterministic ``re_derived_reference`` build (same seeded init
rule) which is tagged as such and never presented as historical.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Final

import torch
import torch.nn as nn

from pes2ts_v5.models.dual_decoder.a0_geometry import (
    A0Backbone,
    DirectMoveDecoder,
    EndpointHead,
    ProgressHead,
    ReactionProcessHead,
)
from pes2ts_v5.models.dual_decoder.contracts import (
    HIDDEN_DIM,
    CoarsePacket,
    DualDecoderError,
)

ENCODER_ACTIVE_PARAMS: Final[int] = 55_392
ENCODER_JOINT_PARAMS: Final[int] = 57_619
N_DECODER_PARAMS: Final[int] = 49
N_PROCESS_PARAMS: Final[int] = 2_178
PAYLOAD_LAYOUT_LEGACY_43: Final[str] = "legacy_v53mp_joint_43"
PAYLOAD_LAYOUT_V542_A0_45: Final[str] = "v542_a0_joint_45"
CHECKPOINT_ORIGIN_HISTORICAL: Final[str] = "historical"
CHECKPOINT_ORIGIN_REDERIVED: Final[str] = "re_derived_reference"
CHECKPOINT_ORIGIN_NEW_A0: Final[str] = "new_version_a0_pretrain"
CHECKPOINT_ORIGINS: Final[tuple[str, ...]] = (
    CHECKPOINT_ORIGIN_HISTORICAL, CHECKPOINT_ORIGIN_REDERIVED,
    CHECKPOINT_ORIGIN_NEW_A0)
SUPERVISION_NAMES: Final[tuple[str, ...]] = (
    "y_teacher", "pair_index", "pair_edit", "frame_weight", "frame_mask",
    "d0", "sample_ids", "curve_ids", "intent_ids")


def state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Frozen key-sorted tensor digest (V5.4.2 ``identity.state_dict_sha256``)."""
    h = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(b"\0")
        h.update(",".join(str(int(d)) for d in tensor.shape).encode("utf-8"))
        h.update(b"\0")
        try:
            raw = tensor.numpy().tobytes()
        except (TypeError, RuntimeError):
            raw = tensor.view(torch.uint8).numpy().tobytes()
        h.update(str(len(raw)).encode("utf-8"))
        h.update(b"\0")
        h.update(raw)
    return h.hexdigest()


def _visible_cuda_devices() -> list[int]:
    try:
        if torch.cuda.is_available():
            return list(range(int(torch.cuda.device_count())))
    except Exception:
        return []
    return []


@contextlib.contextmanager
def forked_global_rng(*, seed: int | None = None) -> Iterator[list[int]]:
    """Fork the CPU + every visible CUDA generator; optionally seed inside."""
    devices = _visible_cuda_devices()
    with torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.manual_seed(int(seed))
        yield devices



class CoarseEncoder(nn.Module):
    """Frozen A0 encoder behind the six-field :class:`CoarsePacket` API."""

    def __init__(self) -> None:
        super().__init__()
        self.move_decoder = DirectMoveDecoder()
        self.backbone = A0Backbone(self.move_decoder)
        self.process_head = ReactionProcessHead()
        active = int(self.backbone.active_param_count)
        joint = int(sum(p.numel() for p in self.parameters()))
        if (active != ENCODER_ACTIVE_PARAMS or joint != ENCODER_JOINT_PARAMS
                or int(self.move_decoder.param_count) != N_DECODER_PARAMS):
            raise DualDecoderError(
                "V661_ENCODER_PARAMS",
                f"encoder params active={active} joint={joint} "
                f"(expected {ENCODER_ACTIVE_PARAMS}/{ENCODER_JOINT_PARAMS})")
        self.origin: str = CHECKPOINT_ORIGIN_REDERIVED
        self.encoder_ckpt_sha256: str = ""
        self.load_audit: dict[str, Any] | None = None
        self.forward_count = 0

    def _refuse_supervision(self, batch: Mapping[str, Any]) -> None:
        leaks = sorted(k for k in SUPERVISION_NAMES if k in batch)
        if leaks:
            raise DualDecoderError(
                "V661_SUPERVISION_LEAK",
                f"encoder received supervision keys {leaks}; labels may never "
                "reach the A0 forward")

    def forward(self, batch: Mapping[str, torch.Tensor]) -> CoarsePacket:
        self._refuse_supervision(batch)
        z, edge_msg, node_h = self.backbone(batch)
        u0 = self.move_decoder(edge_msg, batch["pos"], batch["edge_index"],
                               batch["key_index"], batch["degK"])
        q0_raw = self.process_head.progress_head.raw(z)
        e0 = self.process_head.endpoint_head(z)
        n_graphs = int(z.shape[0])
        n_nodes = int(batch["pos"].shape[0])
        n_keys = int(batch["key_index"].shape[0])
        n_edges = int(batch["edge_index"].shape[1])
        if tuple(node_h.shape) != (n_nodes, HIDDEN_DIM):
            raise DualDecoderError(
                "V661_NODE_H", f"node_h must be [{n_nodes},{HIDDEN_DIM}]")
        packet = CoarsePacket(z=z, edge_msg=edge_msg, node_h=node_h, u0=u0,
                              q0_raw=q0_raw, e0=e0)
        self.forward_count += 1
        _ = n_graphs, n_keys, n_edges
        return packet

    # -- strict historical load (never strict=False) ------------------------
    @classmethod
    def from_seed(cls, seed: int = 17) -> "CoarseEncoder":
        """Deterministic ``re_derived_reference`` build (no historical weights)."""
        with forked_global_rng(seed=int(seed)):
            encoder = cls()
        encoder.origin = CHECKPOINT_ORIGIN_REDERIVED
        encoder.encoder_ckpt_sha256 = state_dict_sha256(encoder.state_dict())
        encoder.load_audit = {
            "strict": True, "origin": CHECKPOINT_ORIGIN_REDERIVED,
            "seed": int(seed), "payload_layout": None,
            "encoder_ckpt_sha256": encoder.encoder_ckpt_sha256}
        return encoder

    @classmethod
    def load(cls, checkpoint: str | Path | Mapping[str, Any], *, seed: int = 17,
             expected_sha256: str | None = None,
             origin: str | None = None) -> "CoarseEncoder":
        """Build + STRICT-load a historical A0 joint checkpoint (45 or 43 keys)."""
        with forked_global_rng(seed=int(seed)):
            encoder = cls()
        payload: Any = checkpoint
        if isinstance(checkpoint, (str, Path)):
            path = Path(checkpoint)
            if not path.is_file():
                raise DualDecoderError(
                    "V661_CKPT_MISSING", f"A0 checkpoint not found: {path}")
            payload = torch.load(str(path), map_location="cpu",
                                 weights_only=False)
        state = payload.get("model", payload) if isinstance(payload, Mapping) \
            else None
        if not isinstance(state, Mapping):
            raise DualDecoderError(
                "V661_CKPT_PAYLOAD", "checkpoint payload must be a mapping")
        declared_origin = None
        if isinstance(payload, Mapping):
            declared_origin = payload.get("origin")
        if origin is None:
            origin = declared_origin
        if origin is None:
            origin = CHECKPOINT_ORIGIN_HISTORICAL
        if str(origin) not in CHECKPOINT_ORIGINS:
            raise DualDecoderError(
                "V661_CKPT_ORIGIN",
                f"encoder checkpoint origin {origin!r} is not one of "
                f"{list(CHECKPOINT_ORIGINS)}")
        if declared_origin is not None and str(declared_origin) != str(origin):
            raise DualDecoderError(
                "V661_CKPT_ORIGIN",
                f"caller origin {origin!r} contradicts the checkpoint tag "
                f"{declared_origin!r}")
        source = {str(k): v for k, v in state.items()}
        sha = state_dict_sha256(source)
        if expected_sha256 and str(expected_sha256).lower() != sha:
            raise DualDecoderError(
                "V661_CKPT_SHA",
                f"checkpoint SHA {sha} != expected {expected_sha256}")
        target = encoder.state_dict()
        legacy_keys = {k for k in target if k not in (
            "move_decoder.w_v.weight", "move_decoder.w_v.bias")}
        if set(source) == legacy_keys and "backbone.w_v.weight" in source:
            layout = PAYLOAD_LAYOUT_LEGACY_43
            mapped = dict(source)
            mapped["move_decoder.w_v.weight"] = source["backbone.w_v.weight"]
            mapped["move_decoder.w_v.bias"] = source["backbone.w_v.bias"]
        elif set(source) == set(target):
            layout = PAYLOAD_LAYOUT_V542_A0_45
            mapped = dict(source)
        else:
            raise DualDecoderError(
                "V661_CKPT_LAYOUT",
                "checkpoint matches neither frozen A0 layout: "
                f"missing={sorted(set(target) - set(source))} "
                f"extra={sorted(set(source) - set(target))}")
        for key, tensor in mapped.items():
            if tuple(tensor.shape) != tuple(target[key].shape):
                raise DualDecoderError(
                    "V661_CKPT_SHAPE",
                    f"{key}: {list(tensor.shape)} != {list(target[key].shape)}")
        encoder.load_state_dict(mapped, strict=True)
        encoder.origin = str(origin)
        encoder.encoder_ckpt_sha256 = sha
        encoder.load_audit = {
            "strict": True, "origin": str(origin),
            "seed": int(seed), "payload_layout": layout,
            "encoder_ckpt_sha256": sha, "n_source_keys": len(source)}
        return encoder


__all__ = [
    "A0Backbone", "CHECKPOINT_ORIGIN_HISTORICAL", "CHECKPOINT_ORIGIN_NEW_A0",
    "CHECKPOINT_ORIGIN_REDERIVED", "CHECKPOINT_ORIGINS",
    "CoarseEncoder", "DirectMoveDecoder", "ENCODER_ACTIVE_PARAMS",
    "ENCODER_JOINT_PARAMS", "EndpointHead", "N_DECODER_PARAMS",
    "N_PROCESS_PARAMS", "PAYLOAD_LAYOUT_LEGACY_43", "PAYLOAD_LAYOUT_V542_A0_45",
    "ProgressHead", "ReactionProcessHead", "forked_global_rng",
    "state_dict_sha256",
]
