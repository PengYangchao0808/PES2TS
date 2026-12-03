"""Frozen Bridge key-key adjacency + 8-dim attributes (plan §5.5).

Split out of :mod:`pes2ts_v5.models.dual_decoder.bridge_geometry` (350-line
gate); the public name is re-exported through ``latent_bridge``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from pes2ts_v5.models.dual_decoder.bridge_spec import (
    KEY_EDGE_TYPE_COVALENT,
    KEY_EDGE_TYPE_SPATIAL,
    KEY_GRAPH_CUTOFF_ANGSTROM,
    KEY_GRAPH_MAX_NEIGHBORS,
    KEY_GRAPH_RBF_CENTERS,
    PAIR_RBF_SIGMA,
)
from pes2ts_v5.models.dual_decoder.records import KEY_EDGE_ATTR_DIM


def _key_edges(view: Mapping[str, torch.Tensor], pairs: Mapping[str, Any],
               n_keys: int) -> tuple[torch.Tensor, torch.Tensor]:
    key_index = pairs["key_index"]
    key_graph = pairs["key_graph"]
    key_pos = view["pos"][key_index]
    n_graphs = int(view["cv_target_delta"].shape[0])
    undirected: dict[tuple[int, int], int] = {}
    for row in range(int(pairs["n_pairs"])):
        undirected[(int(pairs["pair_key_slots"][0, row]),
                    int(pairs["pair_key_slots"][1, row]))] = row
    for graph in range(n_graphs):
        slots = torch.nonzero(key_graph == graph, as_tuple=False).squeeze(-1)
        count = int(slots.numel())
        if count < 2:
            continue
        coords = key_pos[slots]
        distance = (coords.unsqueeze(1) - coords.unsqueeze(0)).norm(dim=-1)
        distance = distance.clone()
        distance.fill_diagonal_(float("inf"))
        take = min(KEY_GRAPH_MAX_NEIGHBORS, count - 1)
        values, indices = torch.topk(distance, k=take, largest=False, dim=-1)
        values_list = values.detach().cpu().tolist()
        indices_list = indices.detach().cpu().tolist()
        slots_list = slots.detach().cpu().tolist()
        for row in range(count):
            candidates: list[tuple[float, int, int, int]] = []
            for column in range(take):
                value = float(values_list[row][column])
                if not value < KEY_GRAPH_CUTOFF_ANGSTROM:
                    continue
                other = int(indices_list[row][column])
                a, b = int(slots_list[row]), int(slots_list[other])
                lower, upper = (a, b) if a < b else (b, a)
                candidates.append((value, b, lower, upper))
            candidates.sort()
            added = 0
            for _value, _other, lower, upper in candidates:
                if added >= KEY_GRAPH_MAX_NEIGHBORS:
                    break
                if (lower, upper) in undirected:
                    continue
                undirected[(lower, upper)] = -1
                added += 1
    items = sorted(undirected.items())
    if items:
        lower = torch.tensor([i[0][0] for i in items], dtype=torch.int64)
        upper = torch.tensor([i[0][1] for i in items], dtype=torch.int64)
        row_of = torch.tensor([i[1] for i in items], dtype=torch.int64)
        difference = key_pos[lower] - key_pos[upper]
        distance = difference.norm(dim=-1)
        centers = torch.tensor(KEY_GRAPH_RBF_CENTERS, dtype=torch.float32)
        rbf = torch.exp(-0.5 * ((distance.unsqueeze(-1) - centers.unsqueeze(0))
                                / PAIR_RBF_SIGMA) ** 2)
        has_pair = row_of >= 0
        absolute = torch.where(
            has_pair,
            pairs["abs_delta"][row_of.clamp_min(0)],
            torch.zeros(len(items)))
        is_changed = has_pair.to(torch.float32)
        edge_type = torch.where(
            has_pair, torch.full_like(is_changed, float(KEY_EDGE_TYPE_COVALENT)),
            torch.full_like(is_changed, float(KEY_EDGE_TYPE_SPATIAL)))
        attributes = torch.cat([distance.unsqueeze(-1), rbf,
                                absolute.unsqueeze(-1),
                                is_changed.unsqueeze(-1),
                                edge_type.unsqueeze(-1)], dim=-1)
    else:
        lower = upper = row_of = torch.zeros(0, dtype=torch.int64)
        attributes = torch.zeros(0, KEY_EDGE_ATTR_DIM)
    key_edge_index = torch.stack([torch.cat([lower, upper]),
                                  torch.cat([upper, lower])], dim=0)
    return key_edge_index, torch.cat([attributes, attributes], dim=0)
