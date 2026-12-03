
from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Final, Mapping

import torch

from pes2ts_v5.models.dual_decoder.coarse_encoder import (
    CHECKPOINT_ORIGIN_HISTORICAL,
    CHECKPOINT_ORIGIN_REDERIVED,
    CoarseEncoder,
    state_dict_sha256,
)
from pes2ts_v5.models.dual_decoder.contracts import (
    QC_ENERGY_REFERENCE_BY_SCHEMA,
    DecoderContextV1,
    DecoderQCInputsV1,
    DualDecoderError,
)
from pes2ts_v5.models.dual_decoder.graph_gnn import ProcessLatentGraphGNN
from pes2ts_v5.models.dual_decoder.latent_bridge import (
    LatentBridge,
    bridge_spec_sha256,
)
from pes2ts_v5.models.dual_decoder.residual_mlp import ResidualMLPMoveDecoder

EXTERNAL_OUTPUT_KEYS: Final[tuple[str, ...]] = (
    "u", "z", "q", "endpoint_logit", "order_score")
QC_SCHEMAS: Final[tuple[str, ...]] = ("eg11", "eg11_es", "none")


def _qc_dims(qc_schema: str) -> tuple[int, int]:
    """(qc_dim switch, graph_qc_dim): eg11 -> (1,1); eg11_es -> (1,2); none -> (0,0)."""
    from pes2ts_v5.models.dual_decoder.records import process_graph_qc_dim
    graph = process_graph_qc_dim(qc_schema)
    return (1 if graph else 0, graph if graph else 0)

def unpermute_to_key_rows(values: torch.Tensor,
                          permutation: torch.Tensor) -> torch.Tensor:
    return values[torch.argsort(permutation)]

class DualDecoderModel(torch.nn.Module):

    def __init__(self, *, encoder: CoarseEncoder, bridge: LatentBridge,
                 move_decoder: ResidualMLPMoveDecoder,
                 process_decoder: ProcessLatentGraphGNN,
                 active_track: str = "move", qc_schema: str = "eg11",
                 qc_groups: tuple[str, ...] = (),
                 endpoint_calibration: str = "none") -> None:
        super().__init__()
        if active_track not in ("move", "process"):
            raise DualDecoderError(
                "V661_TRACK", f"track must be move|process, got {active_track!r}")
        if qc_schema not in QC_SCHEMAS:
            raise DualDecoderError(
                "V661_QC_SCHEMA",
                f"qc_schema must be one of {list(QC_SCHEMAS)}, got "
                f"{qc_schema!r}")
        self.encoder = encoder
        self.bridge = bridge
        self.move_decoder = move_decoder
        self.process_decoder = process_decoder
        self.active_track = str(active_track)
        self.qc_schema = str(qc_schema)
        self.qc_groups = tuple(qc_groups)
        self.endpoint_calibration = str(endpoint_calibration)
        if self.endpoint_calibration == "affine":
            self.log_tau = torch.nn.Parameter(torch.zeros(()))
            self.b = torch.nn.Parameter(torch.zeros(()))
        self.checkpoint_origin = (
            encoder.origin if encoder.origin == CHECKPOINT_ORIGIN_HISTORICAL
            else CHECKPOINT_ORIGIN_REDERIVED)
        self.decoder_origins: dict[str, str] = {
            "move": CHECKPOINT_ORIGIN_REDERIVED,
            "process": CHECKPOINT_ORIGIN_REDERIVED}
        from pes2ts_v5.models.dual_decoder.graph_gnn import p3_param_count
        from pes2ts_v5.models.dual_decoder.residual_mlp import m1_param_count
        qc_dim, graph_qc_dim = _qc_dims(qc_schema)
        expected = (
            m1_param_count(12 * qc_dim,
                           gated=getattr(move_decoder, "qc_gate", "none")
                           == "zscore"),
            p3_param_count(
                graph_dim=64 + graph_qc_dim,
                pair_dim=48 + qc_dim,
                endpoint_head=getattr(process_decoder, "endpoint_head",
                                      "shared"),
                qc_gate=getattr(process_decoder, "qc_gate", "none")
                == "zscore",
                slots=getattr(process_decoder, "qc_slots", 0),
                align_gain=graph_qc_dim >= 2
                and getattr(process_decoder, "qc_gate", "none") == "zscore"))
        if int(move_decoder.n_trainable_params) != expected[0]:
            raise DualDecoderError(
                "V661_MODEL_PARAMS",
                f"M1 has {move_decoder.n_trainable_params} params, expected "
                f"{expected[0]} for qc_schema={qc_schema!r}")
        if int(process_decoder.n_trainable_params) != expected[1]:
            raise DualDecoderError(
                "V661_MODEL_PARAMS",
                f"P3 has {process_decoder.n_trainable_params} params, expected "
                f"{expected[1]} for qc_schema={qc_schema!r}")

    @classmethod
    def build(cls, *, seed: int = 17, active_track: str = "move",
              qc_schema: str = "eg11", qc_groups: tuple[str, ...] = (),
              endpoint_calibration: str = "none",
              endpoint_head: str = "shared",
              endpoint_head_detach: bool = True,
              qc_gate: str = "none",
              qc_gate_stats: str | None = None,
              encoder_checkpoint: str | Path | None = None,
              encoder_expected_sha256: str | None = None,
              encoder_checkpoint_origin: str | None = None,
              move_checkpoint: str | Path | None = None,
              process_checkpoint: str | Path | None = None) -> "DualDecoderModel":
        qc_dim, graph_qc_dim = _qc_dims(qc_schema)
        stats = None
        self_qc_gate_sha = ""
        energy_reference = "none"
        if qc_gate == "zscore":
            from pes2ts_v5.data.qc_gate_stats import load_qc_gate_stats, require_energy_reference
            if qc_gate_stats is None:
                raise DualDecoderError(
                    "V661_QC_GATE_STATS", "qc_gate=zscore needs stats path")
            stats = load_qc_gate_stats(qc_gate_stats)
            energy_reference = QC_ENERGY_REFERENCE_BY_SCHEMA.get(qc_schema, "x0")
            if qc_schema != "eg11":
                # eg11 keeps the historical x0 reference (frozen arms); any other
                # schema must match its declared energy reference fail-closed.
                require_energy_reference(stats, energy_reference)
            if qc_schema == "eg11_es" and not stats.get("p3_graph_ALIGN"):
                raise DualDecoderError(
                    "V661_QC_GATE_STATS", "eg11_es needs p3_graph_ALIGN stats")
            self_qc_gate_sha = str(stats.get("sha256", ""))
        if encoder_checkpoint is not None:
            encoder = CoarseEncoder.load(
                encoder_checkpoint, seed=int(seed),
                expected_sha256=encoder_expected_sha256,
                origin=encoder_checkpoint_origin)
        else:
            encoder = CoarseEncoder.from_seed(int(seed))
        bridge = LatentBridge(encoder_ckpt_sha256=encoder.encoder_ckpt_sha256)
        move = ResidualMLPMoveDecoder(seed=int(seed), qc_dim=12 * qc_dim,
                                      qc_gate=qc_gate, qc_stats=stats)
        process_gate = qc_gate if active_track != "move" else "none"
        process_head = endpoint_head if active_track != "move" else "shared"
        process = ProcessLatentGraphGNN(
            seed=int(seed), qc_dim=qc_dim, graph_qc_dim=graph_qc_dim,
            endpoint_head=process_head,
            endpoint_head_detach=bool(endpoint_head_detach),
            qc_gate=process_gate, qc_stats=stats,
            qc_groups=tuple(qc_groups))
        model = cls(encoder=encoder, bridge=bridge, move_decoder=move,
                    process_decoder=process, active_track=active_track,
                    qc_schema=qc_schema, qc_groups=qc_groups,
                    endpoint_calibration=endpoint_calibration)
        model.qc_gate_stats_sha256 = self_qc_gate_sha
        if move_checkpoint is not None:
            move.load_historical_state(_read_state(move_checkpoint))
            model.decoder_origins["move"] = CHECKPOINT_ORIGIN_HISTORICAL
        if process_checkpoint is not None:
            process.load_historical_state(_read_state(process_checkpoint))
            model.decoder_origins["process"] = CHECKPOINT_ORIGIN_HISTORICAL
        return model

    def forward(self, batch: Mapping[str, torch.Tensor], *,
                qc: DecoderQCInputsV1 | None = None) -> dict[str, torch.Tensor]:
        before = int(self.encoder.forward_count)
        packet = self.encoder(batch)
        if int(self.encoder.forward_count) - before != 1:
            raise DualDecoderError(
                "V661_MODEL_ENCODER_CALLS",
                "one forward must run the CoarseEncoder exactly once")
        device = batch["pos"].device
        if device.type != "cpu":
            cpu_packet = replace(packet, **{
                field.name: getattr(packet, field.name).detach().cpu()
                for field in fields(packet)
                if torch.is_tensor(getattr(packet, field.name))})
            cpu_view = {key: value.detach().cpu()
                        if torch.is_tensor(value) else value
                        for key, value in batch.items()}
            saved_w = self.bridge.w_fixed
            self.bridge.w_fixed = saved_w.detach().cpu()
            try:
                ctx = self.bridge.build_context(cpu_packet, cpu_view)
            finally:
                self.bridge.w_fixed = saved_w
            ctx = replace(ctx, **{
                field.name: getattr(ctx, field.name).to(device)
                for field in fields(ctx)
                if torch.is_tensor(getattr(ctx, field.name))})
        else:
            ctx = self.bridge.build_context(packet, batch)
        permutation = torch.argsort(ctx.key_graph, stable=True)
        out = self._decode(ctx, qc=qc, permutation=permutation)
        out["z"] = ctx.graph_s
        return out

    def forward_context(self, ctx: DecoderContextV1, *,
                        qc: DecoderQCInputsV1 | None = None
                        ) -> dict[str, torch.Tensor]:
        if not isinstance(ctx, DecoderContextV1):
            raise DualDecoderError(
                "V661_MODEL_CONTEXT",
                f"forward_context needs a DecoderContextV1, got "
                f"{type(ctx).__name__}")
        permutation = torch.argsort(ctx.key_graph, stable=True)
        return self._decode(ctx, qc=qc, permutation=permutation)

    def _decode(self, ctx: DecoderContextV1, *,
                qc: DecoderQCInputsV1 | None,
                permutation: torch.Tensor) -> dict[str, torch.Tensor]:
        if qc is not None:
            qc.validate()
            if self.qc_schema == "none":
                raise DualDecoderError(
                    "V661_QC_DISABLED",
                    "this model was built with qc_schema='none' (historical "
                    "parity mode) but a QC view was supplied")
            effective_qc = qc
        elif self.qc_schema == "eg11":
            effective_qc = DecoderQCInputsV1.zeros(
                n_graphs=int(ctx.n_graphs), n_keys=int(ctx.n_keys),
                n_pairs=int(ctx.n_pairs), qc_groups=())
        else:
            effective_qc = None
        qc_groups = tuple(self.qc_groups if effective_qc is None
                          else effective_qc.qc_groups)
        delta_u = self.move_decoder(ctx.move_view(), effective_qc, qc_groups)
        total_u = ctx.u0 + delta_u
        u = unpermute_to_key_rows(total_u, permutation)
        residual = self.process_decoder(ctx.process_view(), effective_qc,
                                        qc_groups)
        q = torch.tanh(ctx.q0_raw + residual.delta_q_raw)
        endpoint = ctx.endpoint0_logit + residual.delta_e
        if self.endpoint_calibration == "affine":
            endpoint = torch.exp(-self.log_tau) * endpoint + self.b
        return {"u": u, "q": q, "endpoint_logit": endpoint, "order_score": q}

    @property
    def encoder_ckpt_sha256(self) -> str:
        return str(self.encoder.encoder_ckpt_sha256)

    def param_report(self) -> dict[str, Any]:
        return {
            "encoder_joint": int(sum(p.numel() for p in self.encoder.parameters())),
            "move": int(self.move_decoder.n_trainable_params),
            "process": int(self.process_decoder.n_trainable_params)
            + (2 if self.endpoint_calibration == "affine" else 0),
            "calibration": 2 if self.endpoint_calibration == "affine"
            else 0,
            "total": int(sum(p.numel() for p in self.parameters())),
            "endpoint_calibration": self.endpoint_calibration,
            "move_qc_gate": getattr(self.move_decoder, "qc_gate", "none"),
            "process_qc_gate": getattr(self.process_decoder, "qc_gate",
                                        "none"),
            "qc_gate_stats_sha256": str(getattr(
                self, "qc_gate_stats_sha256", "")),
            "endpoint_head": getattr(self.process_decoder,
                                      "endpoint_head", "shared"),
            "endpoint_head_detach": bool(getattr(
                self.process_decoder, "endpoint_head_detach", True)),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "schema": "pes2ts_v6_dual_decoder_model_v1",
            "active_track": self.active_track,
            "qc_schema": self.qc_schema,
            "qc_groups": list(self.qc_groups),
            "checkpoint_origin": self.checkpoint_origin,
            "decoder_origins": dict(self.decoder_origins),
            "encoder_ckpt_sha256": self.encoder_ckpt_sha256,
            "bridge_spec_sha256": bridge_spec_sha256(),
            "params": self.param_report(),
            "move": self.move_decoder.describe(),
            "process": self.process_decoder.describe(),
        }

def _read_state(checkpoint: str | Path) -> dict[str, torch.Tensor]:
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    state = payload.get("model", payload) if isinstance(payload, Mapping) \
        else payload
    if not isinstance(state, Mapping):
        raise DualDecoderError(
            "V661_DECODER_CKPT", f"unreadable decoder checkpoint {checkpoint}")
    return {str(k): v for k, v in state.items()}

def load_dual_decoder_from_checkpoint(
        checkpoint: str | Path, *, seed: int = 17, active_track: str = "move",
        qc_schema: str = "eg11", qc_groups: tuple[str, ...] = ()
) -> DualDecoderModel:
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    model = DualDecoderModel.build(
        seed=int(seed), active_track=active_track, qc_schema=qc_schema,
        qc_groups=qc_groups)
    state = payload.get("model_state", payload)
    model.load_state_dict(state, strict=True)
    return model

def state_sha256(model: DualDecoderModel) -> str:
    return state_dict_sha256(model.state_dict())

__all__ = [
    "DualDecoderModel", "EXTERNAL_OUTPUT_KEYS", "QC_SCHEMAS",
    "load_dual_decoder_from_checkpoint", "state_sha256",
    "unpermute_to_key_rows",
]
