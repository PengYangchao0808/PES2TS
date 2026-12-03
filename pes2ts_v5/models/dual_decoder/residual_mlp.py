
from __future__ import annotations

from typing import Final

import torch
import torch.nn.functional as F

from pes2ts_v5.models.dual_decoder.contracts import (
    A_REF,
    HIDDEN_DIM,
    HISTORICAL_M1_PARAMS,
    KEY_V_CHANNELS,
    M1_PARAMS_EG11,
    MOVE_QC_DIM,
    DecoderQCInputsV1,
    DualDecoderError,
    MoveContextV1,
    group_switch_mask,
    masked_qc,
)
from pes2ts_v5.models.dual_decoder.tokens import (
    count_trainable_params,
    deterministic_init,
)

M1_DECODER_ID: Final[str] = "M1"
M1_GRAPH_DIM: Final[int] = 64
M1_BASE_INPUT_DIM: Final[int] = M1_GRAPH_DIM + HIDDEN_DIM + 2 * KEY_V_CHANNELS
M1_HIDDEN_DIM: Final[int] = 136
M1_COEFF_DIM: Final[int] = KEY_V_CHANNELS
M1_INIT_SEED: Final[int] = 17

def m1_input_dim(qc_dim: int) -> int:
    return int(M1_BASE_INPUT_DIM) + int(qc_dim)

def m1_param_count(qc_dim: int, *, gated: bool = False) -> int:
    width = int(m1_input_dim(qc_dim))
    return (width * M1_HIDDEN_DIM + M1_HIDDEN_DIM
            + M1_HIDDEN_DIM * M1_HIDDEN_DIM + M1_HIDDEN_DIM
            + M1_HIDDEN_DIM * M1_COEFF_DIM + M1_COEFF_DIM
            + (int(qc_dim) if gated else 0))

def m1_features(ctx: MoveContextV1, qc: DecoderQCInputsV1 | None,
                qc_groups: tuple[str, ...] = ()) -> torch.Tensor:
    graph = ctx.graph_s[ctx.key_graph]
    scaled_u0 = ctx.u0 / float(A_REF)
    u0_overlap = torch.einsum("kd,kcd->kc", scaled_u0, ctx.key_v)
    channel_norm = ctx.key_v.norm(dim=-1)
    features = [graph, ctx.key_s, u0_overlap, channel_norm]
    if qc is not None:
        enabled = group_switch_mask(int(ctx.key_s.shape[0]), tuple(qc_groups),
                                    device=ctx.key_s.device)
        features.append(masked_qc(qc.move_qc, qc.move_mask, enabled))
    return torch.cat(features, dim=-1)

def expand_m1_state_dict(
        state: dict[str, torch.Tensor], *, qc_dim: int) -> dict[str, torch.Tensor]:
    out = dict(state)
    for key, tensor in state.items():
        if key == "fc1.weight":
            want = (M1_HIDDEN_DIM, M1_BASE_INPUT_DIM)
            if tuple(tensor.shape) != want:
                raise DualDecoderError(
                    "V661_M1_CKPT_SHAPE",
                    f"historical fc1.weight must be {list(want)}, got "
                    f"{list(tensor.shape)}")
            if int(qc_dim):
                widened = torch.zeros(M1_HIDDEN_DIM,
                                      M1_BASE_INPUT_DIM + int(qc_dim))
                widened[:, :M1_BASE_INPUT_DIM] = tensor
                out[key] = widened
    return out

class ResidualMLPMoveDecoder(torch.nn.Module):

    decoder_id: Final[str] = M1_DECODER_ID

    def __init__(self, *, seed: int = M1_INIT_SEED, qc_dim: int = MOVE_QC_DIM,
                 qc_gate: str = "none",
                 qc_stats: dict | None = None) -> None:
        super().__init__()
        self.init_seed = int(seed)
        self.qc_dim = int(qc_dim)
        self.qc_gate = str(qc_gate)
        self.qc_stats = qc_stats if qc_gate == "zscore" else None
        if qc_gate == "zscore" and (not self.qc_dim or qc_stats is None):
            raise DualDecoderError(
                "V661_M1_GATE", "zscore gate needs qc_dim and stats")
        self.qc_gains = torch.nn.Parameter(torch.zeros(self.qc_dim)) \
            if qc_gate == "zscore" else None
        width = m1_input_dim(self.qc_dim)
        with deterministic_init(self.init_seed):
            self.fc1 = torch.nn.Linear(width, M1_HIDDEN_DIM)
            self.fc2 = torch.nn.Linear(M1_HIDDEN_DIM, M1_HIDDEN_DIM)
            self.coeff = torch.nn.Linear(M1_HIDDEN_DIM, M1_COEFF_DIM)
        with torch.no_grad():
            self.coeff.weight.zero_()
            self.coeff.bias.zero_()
            if self.qc_dim and self.qc_gate != "zscore":
                # Non-gated QC: keep the new columns at exact zero (historical
                # parity / placeholder semantics). Gated QC must NOT zero them:
                # zero gains AND zero input columns would give zero gradient to
                # both sides forever (dead gate).
                self.fc1.weight[:, M1_BASE_INPUT_DIM:].zero_()
        measured = count_trainable_params(self)
        expected = m1_param_count(self.qc_dim, gated=self.qc_gate == "zscore")
        if measured != expected:
            raise DualDecoderError(
                "V661_M1_PARAMS",
                f"M1 qc_dim={self.qc_dim} needs {expected} params, measured "
                f"{measured}")
        if self.qc_dim and measured not in (M1_PARAMS_EG11,
                                           M1_PARAMS_EG11 + self.qc_dim):
            raise DualDecoderError("V661_M1_PARAMS",
                                   "eg11 M1 must be 38,904 (+gains)")

    @property
    def n_trainable_params(self) -> int:
        return count_trainable_params(self)

    def forward(self, ctx: MoveContextV1,
                qc: DecoderQCInputsV1 | None = None,
                qc_groups: tuple[str, ...] = ()) -> torch.Tensor:
        if not isinstance(ctx, MoveContextV1):
            raise DualDecoderError(
                "V661_DECODER_CONTEXT_TYPE",
                f"M1 takes a MoveContextV1, got {type(ctx).__name__}")
        if self.qc_gate == "zscore" and qc is not None:
            from dataclasses import replace

            from pes2ts_v5.data.qc_features import QC_GROUP_CANON
            from pes2ts_v5.data.qc_gate_stats import gate_move_qc
            enabled = torch.zeros(self.qc_dim, dtype=torch.bool,
                                  device=qc.move_qc.device)
            mapping = {"E": (0, 1), "Fp": (1, 2), "Fk": (2, 11),
                       "Fe": (11, 12)}
            for group in qc_groups:
                key = QC_GROUP_CANON.get(str(group).upper(), str(group))
                low, high = mapping.get(key, (0, 0))
                enabled[low:high] = True
            gated, keep = gate_move_qc(qc.move_qc, qc.move_mask,
                                       self.qc_stats, self.qc_gains, enabled)
            qc = replace(qc, move_qc=gated, move_mask=keep)
        features = m1_features(ctx, qc, qc_groups)
        expected = m1_input_dim(self.qc_dim)
        if int(features.shape[1]) != expected:
            raise DualDecoderError(
                "V661_M1_INPUT",
                f"M1 features {list(features.shape)} != width {expected}")
        hidden = F.silu(self.fc1(features))
        hidden = F.silu(self.fc2(hidden))
        coeff = self.coeff(hidden)
        return (coeff.unsqueeze(-1) * ctx.key_v).sum(dim=1)

    def load_historical_state(self, state: dict[str, torch.Tensor]) -> None:
        expanded = expand_m1_state_dict(state, qc_dim=self.qc_dim)
        target = self.state_dict()
        missing = sorted(set(target) - set(expanded))
        unexpected = sorted(set(expanded) - set(target))
        if missing or unexpected:
            raise DualDecoderError(
                "V661_M1_CKPT_LAYOUT",
                f"M1 checkpoint keys differ: missing={missing} "
                f"unexpected={unexpected}")
        for key, tensor in expanded.items():
            if tuple(tensor.shape) != tuple(target[key].shape):
                raise DualDecoderError(
                    "V661_M1_CKPT_SHAPE",
                    f"{key}: {list(tensor.shape)} != {list(target[key].shape)}")
        self.load_state_dict(expanded, strict=True)

    def describe(self) -> dict[str, object]:
        return {
            "decoder_id": self.decoder_id, "qc_dim": self.qc_dim,
            "qc_gate": self.qc_gate,
            "widths": [m1_input_dim(self.qc_dim), M1_HIDDEN_DIM,
                       M1_HIDDEN_DIM, M1_COEFF_DIM],
            "n_trainable_params": self.n_trainable_params,
            "init_seed": self.init_seed,
            "historical_params": HISTORICAL_M1_PARAMS,
        }

__all__ = [
    "HISTORICAL_M1_PARAMS", "M1_BASE_INPUT_DIM", "M1_COEFF_DIM",
    "M1_DECODER_ID", "M1_GRAPH_DIM", "M1_HIDDEN_DIM", "M1_INIT_SEED",
    "M1_PARAMS_EG11", "ResidualMLPMoveDecoder", "expand_m1_state_dict",
    "m1_features", "m1_input_dim", "m1_param_count",
]
