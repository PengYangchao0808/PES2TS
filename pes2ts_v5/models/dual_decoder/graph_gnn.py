
from __future__ import annotations

from dataclasses import fields, replace
from typing import Any, Final

import torch

from pes2ts_v5.models.dual_decoder.contracts import (
    HISTORICAL_P3_PARAMS,
    P3_PARAMS_EG11,
    P3_PARAMS_EG11_ES,
    PROCESS_GRAPH_QC_DIM,
    PROCESS_PAIR_QC_DIM,
    DecoderQCInputsV1,
    DualDecoderError,
    ProcessContextV1,
    ProcessResidual,
)
from pes2ts_v5.models.dual_decoder.tokens import (
    N_EDGE_TYPES,
    N_TOKEN_TYPES,
    PAIR_EDGE_FEATURE_DIM,
    PROCESS_INIT_SEED,
    PROCESS_TOKEN_DIM,
    count_trainable_params,
    deterministic_init,
    local_token_edges,
    scatter_messages,
    segment_mean,
    token_tensors,
    zero_init_last_layer,
)

P3_DECODER_ID: Final[str] = "P3"
P3_HIDDEN: Final[int] = 56
P3_LAYERS: Final[int] = 2
P3_OUTPUTS: Final[int] = 2
P3_GRAPH_INPUT_DIM: Final[int] = 64
P3_GRAPH_QC_INPUT_DIM: Final[int] = P3_GRAPH_INPUT_DIM + PROCESS_GRAPH_QC_DIM
P3_PAIR_QC_INPUT_DIM: Final[int] = PROCESS_TOKEN_DIM + PROCESS_PAIR_QC_DIM

def p3_param_count(*, graph_dim: int, pair_dim: int,
                   endpoint_head: str = "shared", qc_gate: bool = False,
                   slots: int = 0, align_gain: bool = False) -> int:
    head = ((P3_HIDDEN + P3_GRAPH_INPUT_DIM) * P3_OUTPUTS + P3_OUTPUTS
            if endpoint_head == "shared" else
            (P3_HIDDEN + P3_GRAPH_INPUT_DIM) * 1 + 1
            + (P3_HIDDEN + P3_GRAPH_INPUT_DIM + slots) * 1 + 1)
    gains = (2 if qc_gate else 0) + (1 if align_gain else 0)
    return (
        graph_dim * P3_HIDDEN + P3_HIDDEN
        + (PROCESS_TOKEN_DIM * P3_HIDDEN + P3_HIDDEN)
        + (pair_dim * P3_HIDDEN + P3_HIDDEN)
        + N_TOKEN_TYPES * P3_HIDDEN + N_EDGE_TYPES * PAIR_EDGE_FEATURE_DIM
        + P3_LAYERS * (
            (2 * P3_HIDDEN + PAIR_EDGE_FEATURE_DIM) * P3_HIDDEN + P3_HIDDEN
            + 2 * P3_HIDDEN * P3_HIDDEN + P3_HIDDEN
            + 2 * 2 * P3_HIDDEN)
        + head + gains)

class _MessageLayer(torch.nn.Module):

    def __init__(self, hidden: int, edge_dim: int) -> None:
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(hidden)
        self.norm2 = torch.nn.LayerNorm(hidden)
        self.message = torch.nn.Linear(2 * hidden + edge_dim, hidden)
        self.update = torch.nn.Linear(2 * hidden, hidden)

    def forward(self, h: torch.Tensor, edges) -> torch.Tensor:
        pre = self.norm1(h)
        sent = self.message(torch.cat(
            (pre[edges.edge_index[0]], pre[edges.edge_index[1]],
             edges.edge_feature), dim=-1))
        aggregated = scatter_messages(sent, edges.edge_index, int(h.shape[0]))
        h = h + aggregated
        return h + self.update(torch.cat((self.norm2(h), aggregated), dim=-1))

def _graph_features(ctx: ProcessContextV1, qc: DecoderQCInputsV1 | None,
                    enabled: bool) -> torch.Tensor:
    if qc is None:
        return ctx.graph_s
    value = qc.process_graph_qc if enabled else torch.zeros_like(
        qc.process_graph_qc)
    keep = qc.process_graph_mask if enabled else torch.zeros_like(
        qc.process_graph_mask)
    value = torch.where(keep, value, torch.zeros_like(value))
    return torch.cat([ctx.graph_s, value], dim=-1)

def _pair_features(ctx: ProcessContextV1, qc: DecoderQCInputsV1 | None,
                   enabled: bool) -> torch.Tensor:
    if qc is None:
        return ctx.pair_s
    value = qc.process_pair_qc if enabled else torch.zeros_like(
        qc.process_pair_qc)
    keep = qc.process_pair_mask if enabled else torch.zeros_like(
        qc.process_pair_mask)
    value = torch.where(keep, value, torch.zeros_like(value))
    return torch.cat([ctx.pair_s, value], dim=-1)

class ProcessLatentGraphGNN(torch.nn.Module):

    decoder_id: Final[str] = P3_DECODER_ID

    def __init__(self, *, hidden: int = P3_HIDDEN, layers: int = P3_LAYERS,
                 seed: int = PROCESS_INIT_SEED, qc_dim: int = 1,
                 graph_qc_dim: int | None = None,
                 endpoint_head: str = "shared",
                 endpoint_head_detach: bool = True,
                 qc_gate: str = "none",
                 qc_stats: dict | None = None,
                 qc_groups: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.init_seed: Final[int] = int(seed)
        self.hidden: Final[int] = int(hidden)
        self.layers: Final[int] = int(layers)
        self.qc_dim = int(qc_dim)
        # eg11_es: graph QC carries [E_start_ref, align_F_dR] (width 2) while the
        # pair QC (Fp) stays width 1.  Defaults to qc_dim so eg11/none are unchanged.
        self.graph_qc_dim = int(graph_qc_dim if graph_qc_dim is not None else qc_dim)
        self.endpoint_head = str(endpoint_head)
        # v2.1 control ablation: when False the decoupled endpoint head trains
        # through the shared trunk (no gradient cut on pooled/graph_s).
        self.endpoint_head_detach = bool(endpoint_head_detach)
        self.qc_gate = str(qc_gate)
        self.qc_stats = qc_stats if qc_gate == "zscore" else None
        if qc_gate == "zscore" and (not self.qc_dim or qc_stats is None):
            raise DualDecoderError(
                "V661_P3_GATE", "zscore gate needs qc_dim and stats")
        enabled_groups = [str(g).upper() for g in qc_groups]
        if not self.qc_dim:
            self.qc_slots = 0
            self.qc_slot_names: list[str] = []
        elif not enabled_groups:
            self.qc_slots = 2
            self.qc_slot_names = ["E", "FP"]
        else:
            self.qc_slot_names = [name for name, label in
                                  (("E", "E"), ("FP", "FP"))
                                  if label in enabled_groups]
            if not self.qc_slot_names:
                self.qc_slot_names = ["E"]
            self.qc_slots = len(self.qc_slot_names)
        graph_dim = P3_GRAPH_INPUT_DIM + self.graph_qc_dim
        pair_dim = PROCESS_TOKEN_DIM + self.qc_dim
        edge_dim = PAIR_EDGE_FEATURE_DIM
        with deterministic_init(self.init_seed):
            self.graph_proj = torch.nn.Linear(graph_dim, self.hidden)
            self.key_proj = torch.nn.Linear(PROCESS_TOKEN_DIM, self.hidden)
            self.pair_proj = torch.nn.Linear(pair_dim, self.hidden)
            self.type_bias = torch.nn.Parameter(
                torch.zeros(N_TOKEN_TYPES, self.hidden))
            self.edge_type_embedding = torch.nn.Embedding(N_EDGE_TYPES, edge_dim)
            self.blocks = torch.nn.ModuleList(
                [_MessageLayer(self.hidden, edge_dim)
                 for _ in range(self.layers)])
            if self.endpoint_head == "shared":
                self.head = torch.nn.Linear(
                    self.hidden + P3_GRAPH_INPUT_DIM, P3_OUTPUTS)
            else:
                self.q_head = torch.nn.Linear(
                    self.hidden + P3_GRAPH_INPUT_DIM, 1)
                self.ep_head = torch.nn.Linear(
                    self.hidden + P3_GRAPH_INPUT_DIM + self.qc_slots, 1)
            if self.qc_gate == "zscore":
                self.qc_e_gain = torch.nn.Parameter(torch.zeros(1))
                self.qc_fp_gain = torch.nn.Parameter(torch.zeros(1))
                if self.graph_qc_dim >= 2:
                    self.qc_align_gain = torch.nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            if self.qc_dim and self.qc_gate != "zscore":
                # Non-gated QC keeps exact-zero new columns (historical parity
                # / placeholder semantics). With gates the columns must keep
                # their deterministic init: zero gains + zero columns would
                # otherwise deadlock (zero gradient on both sides).
                self.graph_proj.weight[:, P3_GRAPH_INPUT_DIM:].zero_()
                self.pair_proj.weight[:, PROCESS_TOKEN_DIM:].zero_()
        if self.endpoint_head == "shared":
            zero_init_last_layer(self.head)
        else:
            for module in (self.q_head, self.ep_head):
                torch.nn.init.zeros_(module.weight)
                torch.nn.init.zeros_(module.bias)
        measured = count_trainable_params(self)
        expected = p3_param_count(graph_dim=graph_dim, pair_dim=pair_dim,
                                  endpoint_head=self.endpoint_head,
                                  qc_gate=self.qc_gate == "zscore",
                                  slots=self.qc_slots,
                                  align_gain=self.graph_qc_dim >= 2
                                  and self.qc_gate == "zscore")
        # eg11_es allowances: +2 gate gains, +1 align gain, +1/+2/+4 ep slots.
        allowed = ((P3_PARAMS_EG11, P3_PARAMS_EG11 + 2, P3_PARAMS_EG11 + 1,
                    P3_PARAMS_EG11 + 4) if self.graph_qc_dim <= 1 else
                   tuple(P3_PARAMS_EG11_ES + k for k in range(0, 9)))
        if measured != expected or (self.qc_dim and measured not in allowed):
            raise DualDecoderError(
                "V661_P3_PARAMS",
                f"P3 qc_dim={self.qc_dim} graph_qc_dim={self.graph_qc_dim} "
                f"measured {measured}, expected {expected} (eg11 target "
                f"{P3_PARAMS_EG11}, eg11_es target {P3_PARAMS_EG11_ES})")

    @property
    def n_trainable_params(self) -> int:
        return count_trainable_params(self)

    def forward(self, ctx: ProcessContextV1,
                qc: DecoderQCInputsV1 | None = None,
                qc_groups: tuple[str, ...] = ()) -> ProcessResidual:
        if not isinstance(ctx, ProcessContextV1):
            raise DualDecoderError(
                "V661_PROCESS_CONTEXT_TYPE",
                f"P3 takes a ProcessContextV1, got {type(ctx).__name__}")
        tokens = token_tensors(ctx)
        device = self.graph_proj.weight.device
        tokens = replace(tokens, **{
            field.name: getattr(tokens, field.name).to(device)
            for field in fields(tokens)
            if torch.is_tensor(getattr(tokens, field.name))})
        graph_enabled = bool(qc is not None and "E" in tuple(qc_groups))
        pair_enabled = bool(qc is not None and "Fp" in tuple(qc_groups))
        align_enabled = bool(qc is not None and "ALIGN" in tuple(qc_groups)
                             and self.graph_qc_dim >= 2)
        if self.qc_gate == "zscore" and qc is not None:
            from pes2ts_v5.data.qc_gate_stats import gate_p3_align, gate_p3_e, gate_p3_fp
            e_value, e_mask = gate_p3_e(
                qc.process_graph_qc[:, :1], qc.process_graph_mask[:, :1],
                self.qc_stats, self.qc_e_gain)
            fp_value, fp_mask = gate_p3_fp(
                qc.process_pair_qc, qc.process_pair_mask, self.qc_stats,
                self.qc_fp_gain)
            if self.graph_qc_dim >= 2:
                a_value, a_mask = gate_p3_align(
                    qc.process_graph_qc[:, 1:2], qc.process_graph_mask[:, 1:2],
                    self.qc_stats, self.qc_align_gain)
                if not align_enabled:
                    a_value, a_mask = torch.zeros_like(a_value), torch.zeros_like(a_mask)
                e_value = torch.cat([e_value, a_value], dim=1)
                e_mask = torch.cat([e_mask, a_mask], dim=1)
            qc = replace(qc, process_graph_qc=e_value,
                         process_graph_mask=e_mask,
                         process_pair_qc=fp_value,
                         process_pair_mask=fp_mask)
        graph_features = _graph_features(ctx, qc, graph_enabled)   # E column (+ALIGN col, exact 0 if disabled)
        if not align_enabled and qc is not None and self.graph_qc_dim >= 2:
            graph_features = torch.cat(
                [graph_features[:, :-1], torch.zeros_like(graph_features[:, -1:])], dim=1)
        pair_features = _pair_features(ctx, qc, pair_enabled)
        hidden = self.type_bias[tokens.token_type]
        if tokens.n_keys:
            hidden = hidden.index_add(
                0, tokens.key_token_rows, self.key_proj(ctx.key_s))
        if tokens.n_pairs:
            hidden = hidden.index_add(
                0, tokens.pair_token_rows, self.pair_proj(pair_features))
        hidden = hidden.index_add(
            0, tokens.graph_token_rows, self.graph_proj(graph_features))
        edges = local_token_edges(ctx, tokens)
        edges = replace(edges, **{
            field.name: getattr(edges, field.name).to(device)
            for field in fields(edges)
            if torch.is_tensor(getattr(edges, field.name))})
        edges = replace(edges, edge_feature=(
            edges.edge_feature + self.edge_type_embedding(edges.edge_type)))
        for block in self.blocks:
            hidden = block(hidden, edges)
        pooled = segment_mean(hidden, tokens.token_graph, tokens.n_graphs)
        if self.endpoint_head == "shared":
            out = self.head(torch.cat((pooled, ctx.graph_s), dim=-1))
            return ProcessResidual(delta_q_raw=out[:, 0],
                                   delta_e=out[:, 1])
        base = torch.cat((pooled, ctx.graph_s), dim=-1)
        delta_q = self.q_head(base)[:, 0]
        slots = []
        if self.qc_slots and qc is not None:
            graph_count = int(base.shape[0])
            e_value = qc.process_graph_qc[:, :1]      # E slot: first graph QC column only
            fp_raw = qc.process_pair_qc.reshape(-1, 1)
            pair_graph = ctx.pair_graph.long()
            fp_sum = torch.zeros((graph_count, 1), dtype=fp_raw.dtype,
                                 device=fp_raw.device).index_add(
                0, pair_graph, fp_raw)
            fp_count = torch.zeros((graph_count, 1), dtype=fp_raw.dtype,
                                   device=fp_raw.device).index_add(
                0, pair_graph, torch.ones_like(fp_raw))
            fp_value = fp_sum / fp_count.clamp(min=1.0)
            values = {"E": e_value, "FP": fp_value}
            slots = [values[name] for name in self.qc_slot_names]
        elif self.qc_slots:
            slots = [torch.zeros((int(base.shape[0]), 1),
                                 dtype=base.dtype, device=base.device)
                     for _ in self.qc_slot_names]
        pooled_ep = pooled.detach() if self.endpoint_head_detach else pooled
        graph_ep = (ctx.graph_s.detach() if self.endpoint_head_detach
                    else ctx.graph_s)
        ep_input = torch.cat([pooled_ep, graph_ep, *slots], dim=-1)
        return ProcessResidual(delta_q_raw=delta_q,
                               delta_e=self.ep_head(ep_input)[:, 0])

    def load_historical_state(self, state: dict[str, torch.Tensor]) -> None:
        expanded = dict(state)
        for key, width in (("graph_proj.weight", P3_GRAPH_INPUT_DIM),
                           ("pair_proj.weight", PROCESS_TOKEN_DIM)):
            tensor = state.get(key)
            if tensor is None:
                continue
            if tuple(tensor.shape) != (P3_HIDDEN, width):
                raise DualDecoderError(
                    "V661_P3_CKPT_SHAPE",
                    f"historical {key} must be [{P3_HIDDEN},{width}], got "
                    f"{list(tensor.shape)}")
            if self.qc_dim:
                width_qc = (self.graph_qc_dim if key.startswith("graph_proj")
                            else self.qc_dim)
                widened = torch.zeros(P3_HIDDEN, width + width_qc)
                widened[:, :width] = tensor
                expanded[key] = widened
        target = self.state_dict()
        missing = sorted(set(target) - set(expanded))
        unexpected = sorted(set(expanded) - set(target))
        if missing or unexpected:
            raise DualDecoderError(
                "V661_P3_CKPT_LAYOUT",
                f"P3 checkpoint keys differ: missing={missing} "
                f"unexpected={unexpected}")
        for key, tensor in expanded.items():
            if tuple(tensor.shape) != tuple(target[key].shape):
                raise DualDecoderError(
                    "V661_P3_CKPT_SHAPE",
                    f"{key}: {list(tensor.shape)} != {list(target[key].shape)}")
        self.load_state_dict(expanded, strict=True)

    def describe(self) -> dict[str, Any]:
        return {
            "decoder_id": self.decoder_id, "hidden": int(self.hidden),
            "layers": int(self.layers), "qc_dim": self.qc_dim,
            "n_trainable_params": self.n_trainable_params,
            "init_seed": int(self.init_seed),
            "historical_params": HISTORICAL_P3_PARAMS,
            "edge_feature_dim": PAIR_EDGE_FEATURE_DIM,
            "endpoint_head_detach": bool(self.endpoint_head_detach),
        }

__all__ = [
    "HISTORICAL_P3_PARAMS", "P3_DECODER_ID", "P3_GRAPH_INPUT_DIM",
    "P3_HIDDEN", "P3_LAYERS", "P3_OUTPUTS", "P3_PAIR_QC_INPUT_DIM",
    "P3_PARAMS_EG11", "P3_PARAMS_EG11_ES", "ProcessLatentGraphGNN",
    "p3_param_count",
]
