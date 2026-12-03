"""A0 legacy Star-EGNN geometry, shared move decoder and the A0 heads.

Split out of :mod:`pes2ts_v5.models.dual_decoder.coarse_encoder` (350-line
gate); re-exported from there so imports stay stable.  Math is the frozen
V5.4.2/V5.4.3 A0 implementation, op-for-op.
"""

from __future__ import annotations

from typing import Final, Mapping

import torch
import torch.nn as nn

from pes2ts_v5.models.dual_decoder.contracts import (
    A_REF,
    CV_MAX,
    EDGE_INPUT_DIM,
    EDGE_MSG_DIM,
    ELEM_DIM,
    HIDDEN_DIM,
    NODE_FEATURE_DIM,
    Z_DIM,
    DualDecoderError,
)

#: Decoder parameter count (``w_v = Linear(48,1)``).
N_DECODER_PARAMS: Final[int] = 49

class DirectMoveDecoder(nn.Module):
    """Shared MOVE readout ``u = (a_ref/degK)·Σ tanh(w_v·m_ij)·r̂_ij`` (49 params)."""

    def __init__(self) -> None:
        super().__init__()
        self.w_v = nn.Linear(EDGE_MSG_DIM, 1)
        n_params = int(sum(p.numel() for p in self.parameters()))
        if n_params != N_DECODER_PARAMS:
            raise DualDecoderError(
                "V661_DECODER_PARAMS", f"decoder has {n_params} params")

    @property
    def a_ref(self) -> float:
        return float(A_REF)

    @property
    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, edge_msg: torch.Tensor, pos: torch.Tensor,
                edge_index: torch.Tensor, key_index: torch.Tensor,
                degK: torch.Tensor) -> torch.Tensor:
        dtype = self.w_v.weight.dtype
        n_nodes = int(pos.shape[0])
        n_keys = int(key_index.shape[0])
        pos = pos.to(dtype=dtype)
        edge_index = edge_index.long()
        key_index = key_index.long()
        src, dst = edge_index[0], edge_index[1]
        u = torch.zeros(n_keys, 3, dtype=dtype, device=pos.device)
        if int(edge_msg.shape[0]) > 0:
            coeff = torch.tanh(self.w_v(edge_msg))
            rel = pos[src] - pos[dst]
            unit = rel / (rel.norm(dim=-1, keepdim=True) + 0.1)
            slot = torch.full((n_nodes,), -1, dtype=torch.long, device=pos.device)
            slot[key_index] = torch.arange(n_keys, dtype=torch.long,
                                           device=pos.device)
            dst_slot = slot[dst]
            keep = dst_slot >= 0
            if bool(keep.any()):
                u = u.index_add(0, dst_slot[keep], (coeff * unit)[keep])
        deg_scale = (float(A_REF) / degK[key_index].to(dtype=dtype).clamp(
            min=1.0)).unsqueeze(-1)
        return deg_scale * u


class ProgressHead(nn.Module):
    """Frozen progress head: ``q = tanh(Linear(64,32) → SiLU → Linear(32,1))``."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(Z_DIM, 32)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(self.act(self.fc1(z)))).squeeze(-1)

    def raw(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(z))).squeeze(-1)


class EndpointHead(nn.Module):
    """Frozen endpoint head: ``Linear(64,1)`` raw logit (no sigmoid)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(Z_DIM, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z).squeeze(-1)


class ReactionProcessHead(nn.Module):
    """Shared PROCESS head: ``q``, ``endpoint_logit`` and ``order_score is q``."""

    def __init__(self) -> None:
        super().__init__()
        self.progress_head = ProgressHead()
        self.endpoint_head = EndpointHead()

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        q = self.progress_head(z)
        return {"q": q, "endpoint_logit": self.endpoint_head(z),
                "order_score": q}


class A0Backbone(nn.Module):
    """A0 legacy Star-EGNN (hidden 48, 3 layers; exact frozen StarEGNNV3 math)."""

    def __init__(self, move_decoder: DirectMoveDecoder) -> None:
        super().__init__()
        self.hidden = HIDDEN_DIM
        self.n_layers = 3
        self.elem_emb = nn.Embedding(119, ELEM_DIM)
        self.node_proj = nn.Linear(ELEM_DIM + NODE_FEATURE_DIM, HIDDEN_DIM)
        node_in = HIDDEN_DIM + HIDDEN_DIM + CV_MAX + 1
        msg_in = HIDDEN_DIM + HIDDEN_DIM + EDGE_INPUT_DIM
        self.message_mlp = nn.ModuleList([
            nn.Sequential(nn.Linear(msg_in, HIDDEN_DIM), nn.SiLU(),
                          nn.Linear(HIDDEN_DIM, HIDDEN_DIM))
            for _ in range(self.n_layers)])
        self.node_mlp = nn.ModuleList([
            nn.Sequential(nn.Linear(node_in, HIDDEN_DIM), nn.SiLU(),
                          nn.Linear(HIDDEN_DIM, HIDDEN_DIM))
            for _ in range(self.n_layers)])
        self.norm_h = nn.ModuleList([nn.LayerNorm(HIDDEN_DIM)
                                     for _ in range(self.n_layers)])
        self.w_v = nn.Linear(HIDDEN_DIM, 1)
        self.z_head = nn.Linear(2 * HIDDEN_DIM, Z_DIM)
        # adopt the decoder's w_v MODULE (shared parameter, 49 params once)
        self.w_v = move_decoder.w_v
        if int(sum(p.numel() for p in self.parameters())) != 55_441:
            raise DualDecoderError(
                "V661_A0_PARAMS",
                f"A0 backbone has {sum(p.numel() for p in self.parameters())} "
                "params, expected 55,441 (shared w_v counted once)")

    @property
    def active_param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters())) - N_DECODER_PARAMS

    def forward(self, batch: Mapping[str, torch.Tensor]
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(z [G,64], edge_msg [E,48], node_h [N,48])``."""
        z_atomic = batch["z"]
        if int(z_atomic.numel()) and (int(z_atomic.max()) > 118
                                      or int(z_atomic.min()) < 1):
            raise DualDecoderError("V661_Z_RANGE", "z must lie in 1..118")
        pos = batch["pos"].to(dtype=self.node_proj.weight.dtype)
        edge_index = batch["edge_index"].long()
        graph_index = batch["graph_index"].long()
        key_index = batch["key_index"].long()
        is_key = batch["is_key"].to(dtype=pos.dtype)
        degk = batch["degK"].to(dtype=pos.dtype)
        role = batch["intent_role"].to(dtype=pos.dtype)
        edge_in = torch.cat([
            batch["edge_attr"].to(dtype=pos.dtype),
            batch["b_src"].to(dtype=pos.dtype).unsqueeze(-1),
            batch["b_tgt"].to(dtype=pos.dtype).unsqueeze(-1),
            batch["delta_b_intent"].to(dtype=pos.dtype).unsqueeze(-1),
            batch["abs_delta"].to(dtype=pos.dtype).unsqueeze(-1),
            batch["is_changed"].to(dtype=pos.dtype).unsqueeze(-1)], dim=-1)
        cv_delta = batch["cv_target_delta"].to(dtype=pos.dtype)
        signed = batch["signed_intent"].to(dtype=pos.dtype)
        n_nodes = int(pos.shape[0])
        n_graphs = int(cv_delta.shape[0])
        src, dst = edge_index[0], edge_index[1]
        degk_norm = degk.clamp(min=0.0, max=4.0) / 4.0
        h = self.node_proj(torch.cat([
            self.elem_emb(z_atomic.long()),
            torch.cat([is_key.unsqueeze(-1), degk_norm.unsqueeze(-1), role],
                      dim=-1)], dim=-1))
        cond_nodes = torch.cat([cv_delta, signed.unsqueeze(-1)], dim=-1)[
            graph_index]
        last_messages = None
        for layer in range(self.n_layers):
            messages = self.message_mlp[layer](torch.cat(
                [h[src], h[dst], edge_in], dim=-1))
            agg = torch.zeros_like(h).index_add(0, dst, messages)
            counts = torch.zeros(n_nodes, dtype=pos.dtype,
                                 device=pos.device).index_add(
                0, dst, torch.ones_like(dst, dtype=pos.dtype))
            agg = agg / counts.clamp(min=1.0).unsqueeze(-1)
            h = self.norm_h[layer](h + self.node_mlp[layer](
                torch.cat([h, agg, cond_nodes], dim=-1)))
            last_messages = messages
        key_graph = graph_index[key_index]
        k_sum = torch.zeros(n_graphs, HIDDEN_DIM, dtype=pos.dtype,
                            device=pos.device).index_add(
            0, key_graph, h[key_index])
        k_count = torch.zeros(n_graphs, dtype=pos.dtype, device=pos.device).index_add(
            0, key_graph, torch.ones(int(key_index.numel()), dtype=pos.dtype,
                                     device=pos.device))
        k_mean = k_sum / k_count.clamp(min=1.0).unsqueeze(-1)
        g_sum = torch.zeros(n_graphs, HIDDEN_DIM, dtype=pos.dtype,
                            device=pos.device).index_add(0, graph_index, h)
        g_count = torch.zeros(n_graphs, dtype=pos.dtype, device=pos.device).index_add(
            0, graph_index, torch.ones_like(graph_index, dtype=pos.dtype))
        g_mean = g_sum / g_count.clamp(min=1.0).unsqueeze(-1)
        z = torch.tanh(self.z_head(torch.cat([g_mean, k_mean], dim=-1)))
        return z, last_messages, h
