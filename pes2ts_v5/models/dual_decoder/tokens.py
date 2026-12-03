"""PROCESS token layout, initialisation discipline and scatter helpers.

Ported from the frozen V5.4.3 ``pes2ts_core/pesn/models/v543/process/tokens.py``
(token definition / local adjacency / segment pooling only; the candidate
mixing operators live in :mod:`residual_mlp` and :mod:`graph_gnn`).

Frozen rules reproduced verbatim:

* token layout per graph is ``[graph, keys…, pairs…]``; ``token_type`` is
  ``0=graph / 1=key / 2=pair``; ``token_index`` is ``-1`` on the graph token;
* the local adjacency is token-only (graph token ↔ its tokens; pair token ↔ its
  two endpoint key tokens) because the PROCESS view carries no ``key_edge_*``;
* the P3 edge feature is the invariant ``pair_s[20:28]`` slice;
* deterministic initialisation runs inside ``torch.random.fork_rng(devices=[])``
  so building a decoder can never perturb the sampler stream, and the last
  residual layer is zero-initialised (``δq = δe = 0``).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final, Iterator

import torch

from pes2ts_v5.models.dual_decoder.contracts import (
    HIDDEN_DIM,
    PAIR_S_DIM,
    PROCESS_CONTEXT_FIELDS,
    DualDecoderError,
    ProcessContextV1,
)

TOKEN_TYPE_GRAPH: Final[int] = 0
TOKEN_TYPE_KEY: Final[int] = 1
TOKEN_TYPE_PAIR: Final[int] = 2
N_TOKEN_TYPES: Final[int] = 3
PROCESS_TOKEN_DIM: Final[int] = HIDDEN_DIM
PAIR_EDGE_FEATURE_SLICE: Final[tuple[int, int]] = (20, 28)
PAIR_EDGE_FEATURE_DIM: Final[int] = (
    PAIR_EDGE_FEATURE_SLICE[1] - PAIR_EDGE_FEATURE_SLICE[0])
EDGE_TYPE_GRAPH_TOKEN: Final[int] = 0
EDGE_TYPE_PAIR_KEY: Final[int] = 1
N_EDGE_TYPES: Final[int] = 2
PROCESS_INIT_SEED: Final[int] = 17


@contextmanager
def deterministic_init(seed: int) -> Iterator[None]:
    """Create modules inside a forked, explicitly seeded RNG scope."""
    value = int(seed)
    if value < 0:
        raise DualDecoderError("V661_SEED", f"seed must be >= 0, got {value}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(value)
        yield


def zero_init_last_layer(layer: torch.nn.Linear) -> torch.nn.Linear:
    """Zero the weight AND bias of the last residual layer (frozen §4.5)."""
    with torch.no_grad():
        layer.weight.zero_()
        if layer.bias is not None:
            layer.bias.zero_()
    return layer


def count_trainable_params(module: torch.nn.Module) -> int:
    return int(sum(int(p.numel()) for p in module.parameters()))


@dataclass(frozen=True, slots=True)
class TokenTensors:
    """Row indices of the frozen ``[graph, keys…, pairs…]`` token layout."""

    token_type: torch.Tensor
    token_graph: torch.Tensor
    token_ptr: torch.Tensor
    token_index: torch.Tensor
    graph_token_rows: torch.Tensor
    key_token_rows: torch.Tensor
    pair_token_rows: torch.Tensor
    n_graphs: int
    n_keys: int
    n_pairs: int
    n_tokens: int

    @property
    def key_row_of_token(self) -> torch.Tensor:
        return self.token_index[self.key_token_rows]

    @property
    def pair_row_of_token(self) -> torch.Tensor:
        return self.token_index[self.pair_token_rows]


def token_tensors(ctx: ProcessContextV1) -> TokenTensors:
    """Validate and index the token layout of a PROCESS context."""
    if not isinstance(ctx, ProcessContextV1):
        raise DualDecoderError(
            "V661_PROCESS_CONTEXT_TYPE",
            f"PROCESS decoder takes a ProcessContextV1, got "
            f"{type(ctx).__name__}")
    types = ctx.token_type.to(torch.long)
    graph = ctx.token_graph.to(torch.long)
    ptr = ctx.token_ptr.to(torch.long)
    index = ctx.token_index.to(torch.long)
    n_graphs = int(ctx.graph_s.shape[0])
    n_keys = int(ctx.key_s.shape[0])
    n_pairs = int(ctx.pair_s.shape[0])
    n_tokens = int(index.shape[0])
    if int(ptr.shape[0]) != n_graphs + 1 or int(ptr[-1]) != n_tokens:
        raise DualDecoderError(
            "V661_TOKEN_LAYOUT",
            f"token_ptr must be [G+1] ending at T; G={n_graphs}, T={n_tokens}")
    if n_tokens != n_graphs + n_keys + n_pairs:
        raise DualDecoderError(
            "V661_TOKEN_LAYOUT",
            f"T={n_tokens} != G+K+P={n_graphs + n_keys + n_pairs}")
    if n_tokens and (int(types.min()) < 0 or int(types.max()) > 2):
        raise DualDecoderError("V661_TOKEN_LAYOUT", "token_type must be 0/1/2")
    graph_rows: list[int] = []
    for g in range(n_graphs):
        start, stop = int(ptr[g]), int(ptr[g + 1])
        if stop <= start or int(types[start]) != TOKEN_TYPE_GRAPH:
            raise DualDecoderError(
                "V661_TOKEN_LAYOUT",
                f"graph {g} must start with a non-empty graph token span")
        graph_rows.append(start)
    key_rows = torch.nonzero(types == TOKEN_TYPE_KEY, as_tuple=False).flatten()
    pair_rows = torch.nonzero(types == TOKEN_TYPE_PAIR, as_tuple=False).flatten()
    if int(key_rows.numel()) != n_keys or int(pair_rows.numel()) != n_pairs:
        raise DualDecoderError(
            "V661_TOKEN_INDEX",
            f"{int(key_rows.numel())} key / {int(pair_rows.numel())} pair tokens "
            f"for K={n_keys} / P={n_pairs}")
    if n_keys and int(torch.unique(index[key_rows]).numel()) != n_keys:
        raise DualDecoderError("V661_TOKEN_INDEX", "key tokens must cover rows")
    if n_pairs and int(torch.unique(index[pair_rows]).numel()) != n_pairs:
        raise DualDecoderError(
            "V661_TOKEN_INDEX", "pair tokens must cover rows")
    return TokenTensors(
        token_type=types, token_graph=graph, token_ptr=ptr, token_index=index,
        graph_token_rows=torch.tensor(graph_rows, dtype=torch.long),
        key_token_rows=key_rows, pair_token_rows=pair_rows,
        n_graphs=n_graphs, n_keys=n_keys, n_pairs=n_pairs, n_tokens=n_tokens)


def _prefix_counts(assignment: torch.Tensor, n_graphs: int) -> torch.Tensor:
    if int(assignment.numel()) == 0:
        return torch.zeros(n_graphs, dtype=torch.int64)
    return torch.bincount(assignment.to(torch.int64), minlength=n_graphs)


def build_token_layout(key_graph: torch.Tensor, pair_graph: torch.Tensor,
                       n_graphs: int, n_keys: int, n_pairs: int
                       ) -> tuple[torch.Tensor, ...]:
    """Build ``token_*``/``key_ptr``/``pair_ptr`` for the frozen layout."""
    key_counts = _prefix_counts(key_graph, n_graphs)
    pair_counts = _prefix_counts(pair_graph, n_graphs)
    key_ptr = torch.zeros(n_graphs + 1, dtype=torch.int64)
    pair_ptr = torch.zeros(n_graphs + 1, dtype=torch.int64)
    if n_graphs:
        key_ptr[1:] = torch.cumsum(key_counts, dim=0)
        pair_ptr[1:] = torch.cumsum(pair_counts, dim=0)
    index_values: list[int] = []
    type_values: list[int] = []
    graph_values: list[int] = []
    key_list = key_ptr.tolist()
    pair_list = pair_ptr.tolist()
    for graph in range(n_graphs):
        index_values.append(-1)
        type_values.append(TOKEN_TYPE_GRAPH)
        graph_values.append(graph)
        for row in range(key_list[graph], key_list[graph + 1]):
            index_values.append(row)
            type_values.append(TOKEN_TYPE_KEY)
            graph_values.append(graph)
        for row in range(pair_list[graph], pair_list[graph + 1]):
            index_values.append(row)
            type_values.append(TOKEN_TYPE_PAIR)
            graph_values.append(graph)
    token_counts = key_counts + pair_counts + torch.ones(
        n_graphs, dtype=torch.int64)
    token_ptr = torch.zeros(n_graphs + 1, dtype=torch.int64)
    if n_graphs:
        token_ptr[1:] = torch.cumsum(token_counts, dim=0)
    return (torch.tensor(index_values, dtype=torch.int64),
            torch.tensor(type_values, dtype=torch.int8),
            torch.tensor(graph_values, dtype=torch.int64),
            token_ptr, key_ptr, pair_ptr)


@dataclass(frozen=True, slots=True)
class TokenEdges:
    """Directed local token edges plus their frozen edge features."""

    edge_index: torch.Tensor
    edge_feature: torch.Tensor
    edge_type: torch.Tensor

    @property
    def n_edges(self) -> int:
        return int(self.edge_index.shape[1])


def local_token_edges(ctx: ProcessContextV1, tokens: TokenTensors) -> TokenEdges:
    """Build the within-graph token adjacency (frozen §5.5 / §6.3 :554).

    Frozen rule: every non-graph token is connected to its graph token (both
    directions) and every pair token to BOTH endpoint key tokens (both
    directions), then ``(src, dst)`` duplicates are dropped.  The two row
    maps below are ``key row -> key token row`` and ``pair row -> pair token
    row``; mixing them up shifts the pair↔key edges onto graph tokens (the
    Gate 2-A regression W3 found).
    """
    device = ctx.pair_s.device
    key_token_of_row = torch.zeros(tokens.n_keys, dtype=torch.long,
                                   device=device)
    if tokens.n_keys:
        key_token_of_row.index_copy_(
            0, tokens.key_row_of_token, tokens.key_token_rows)
    pair_token_of_row = torch.zeros(max(tokens.n_pairs, 1), dtype=torch.long,
                                    device=device)
    if tokens.n_pairs:
        pair_token_of_row.index_copy_(
            0, tokens.pair_row_of_token, tokens.pair_token_rows)
    sources: list[int] = []
    targets: list[int] = []
    pair_rows: list[int] = []
    edge_types: list[int] = []
    for g in range(tokens.n_graphs):
        start = int(tokens.token_ptr[g])
        stop = int(tokens.token_ptr[g + 1])
        for row in range(start + 1, stop):
            sources.extend((start, row))
            targets.extend((row, start))
            edge_types.extend((EDGE_TYPE_GRAPH_TOKEN, EDGE_TYPE_GRAPH_TOKEN))
            pair_rows.extend((-1, -1))
    if tokens.n_pairs:
        for pair_row in range(tokens.n_pairs):
            pair_token = int(pair_token_of_row[pair_row])
            for side in range(2):
                key_row = int(ctx.intent_pair_index[side, pair_row])
                if not 0 <= key_row < tokens.n_keys:
                    raise DualDecoderError(
                        "V661_TOKEN_INDEX",
                        f"intent_pair_index[{side},{pair_row}]={key_row} "
                        f"outside [0,{tokens.n_keys})")
                key_token = int(key_token_of_row[key_row])
                sources.extend((pair_token, key_token))
                targets.extend((key_token, pair_token))
                edge_types.extend((EDGE_TYPE_PAIR_KEY, EDGE_TYPE_PAIR_KEY))
                pair_rows.extend((pair_row, pair_row))
    width = PAIR_EDGE_FEATURE_DIM
    keep_src: list[int] = []
    keep_dst: list[int] = []
    keep_pair: list[int] = []
    keep_type: list[int] = []
    seen: set[tuple[int, int]] = set()
    for position, (src, dst) in enumerate(zip(sources, targets)):
        if src == dst or (src, dst) in seen:
            continue
        seen.add((src, dst))
        keep_src.append(int(src))
        keep_dst.append(int(dst))
        keep_pair.append(int(pair_rows[position]))
        keep_type.append(int(edge_types[position]))
    if not keep_src:
        return TokenEdges(
            edge_index=torch.zeros(2, 0, dtype=torch.long, device=device),
            edge_feature=ctx.pair_s.new_zeros((0, width)),
            edge_type=torch.zeros(0, dtype=torch.long, device=device))
    low, high = PAIR_EDGE_FEATURE_SLICE
    pair_feature = ctx.pair_s[:, low:high]
    features = [
        pair_feature[row] if row >= 0
        else ctx.pair_s.new_zeros((width,))
        for row in keep_pair]
    return TokenEdges(
        edge_index=torch.tensor([keep_src, keep_dst], dtype=torch.long,
                                device=device),
        edge_feature=torch.stack(features).contiguous(),
        edge_type=torch.tensor(keep_type, dtype=torch.long, device=device))


def scatter_messages(messages: torch.Tensor, edge_index: torch.Tensor,
                     n_tokens: int) -> torch.Tensor:
    """Sum ``messages [E,d]`` into their destination token rows."""
    out = messages.new_zeros((int(n_tokens), int(messages.shape[-1])))
    out.index_add_(0, edge_index[1], messages)
    return out


def segment_mean(x: torch.Tensor, graph: torch.Tensor, n_graphs: int
                 ) -> torch.Tensor:
    """Per-graph mean of ``x [n,d]`` over rows carrying each graph id."""
    sums = x.new_zeros((int(n_graphs), int(x.shape[-1]))).index_add_(
        0, graph, x)
    counts = x.new_zeros((int(n_graphs),)).index_add_(
        0, graph, x.new_ones((int(x.shape[0]),)))
    if bool((counts <= 0).any()):
        raise DualDecoderError(
            "V661_POOL_EMPTY",
            "every graph must contribute at least one token (frozen §5.2)")
    return sums / counts.unsqueeze(-1)


__all__ = [
    "EDGE_TYPE_GRAPH_TOKEN", "EDGE_TYPE_PAIR_KEY", "N_EDGE_TYPES",
    "N_TOKEN_TYPES", "PAIR_EDGE_FEATURE_DIM", "PAIR_EDGE_FEATURE_SLICE",
    "PROCESS_CONTEXT_FIELDS", "PROCESS_INIT_SEED", "PROCESS_TOKEN_DIM",
    "PAIR_S_DIM", "TOKEN_TYPE_GRAPH", "TOKEN_TYPE_KEY", "TOKEN_TYPE_PAIR",
    "TokenEdges", "TokenTensors", "count_trainable_params",
    "deterministic_init", "local_token_edges", "scatter_messages",
    "segment_mean", "token_tensors", "zero_init_last_layer",
]
