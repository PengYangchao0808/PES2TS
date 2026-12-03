"""Frozen F3 forward-view geometry builder (torch-free numpy).

Split out of :mod:`pes2ts_v5.data.forward_view_export` (350-line gate) and
re-exported there.  Reproduces the frozen v3 feature contract: covalent-union
edges, radius neighbours (4.5 Å / 32 nearest), the 17 packed ``edge_attr``
slots, explicit ``delta_b_intent``, K = changed-bond �?CV atoms and the
canonical i<j event pairs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final, Mapping

import numpy as np

SPATIAL_CUTOFF: Final[float] = 4.5
SPATIAL_MAX_NEIGHBORS: Final[int] = 32
RBF_SIGMA: Final[float] = 0.3
RBF_CUTOFF: Final[float] = 4.5
N_RBF: Final[int] = 12
CV_MAX: Final[int] = 4
EDGE_PACK_DIM: Final[int] = 17
EDGE_PACK_IS_SPATIAL: Final[int] = 12
EDGE_PACK_COVALENT: Final[int] = 13
EDGE_PACK_AROMATIC: Final[int] = 14
EDGE_PACK_B_MIN: Final[int] = 15
EDGE_PACK_B_MAX: Final[int] = 16
FORWARD_VIEW_SCHEMA: Final[str] = "pes2ts_v61_forward_view_shard_v1"


class ExportError(RuntimeError):
    """Typed exporter refusal."""


def _rbf_centers() -> np.ndarray:
    return np.linspace(0.0, RBF_CUTOFF, N_RBF, dtype=np.float64)


def _parse_bonds(payload: str) -> tuple[tuple[int, int, float], ...]:
    doc = json.loads(payload) if payload.strip() else {}
    bonds = doc.get("bonds") if isinstance(doc, dict) else doc
    out = []
    for item in bonds or ():
        i, j, order = int(item[0]), int(item[1]), float(item[2])
        a, b = (i, j) if i < j else (j, i)
        out.append((a, b, order))
    return tuple(out)


def _parse_atoms(payload: str) -> tuple[int, ...]:
    doc = json.loads(payload) if payload.strip() else {}
    atoms = doc.get("atoms") if isinstance(doc, dict) else None
    return tuple(int(a) for a in atoms) if atoms else ()


def _parse_delta(payload: str) -> dict[tuple[int, int], float]:
    doc = json.loads(payload) if payload.strip() else []
    out: dict[tuple[int, int], float] = {}
    for item in doc or ():
        i, j, delta = int(item[0]), int(item[1]), float(item[2])
        a, b = (i, j) if i < j else (j, i)
        out[(a, b)] = delta
    return out


def _parse_cv(payload: str) -> tuple[tuple[int, int], ...]:
    doc = json.loads(payload) if payload.strip() else []
    if isinstance(doc, dict):
        coords = doc.get("coordinates", ())
    else:
        coords = doc
    return tuple((int(c[0]), int(c[1])) for c in coords or ())


@dataclass(frozen=True)
class IntentRecord:
    """Compact per-intent topology (G_src/G_tgt orders + change list)."""

    curve_id: str
    direction: str
    atoms: tuple[int, ...]
    orders: Mapping[tuple[int, int], tuple[float, float]]
    delta_b: Mapping[tuple[int, int], float]
    cv_coordinates: tuple[tuple[int, int], ...]
    cv_target_deltas: tuple[float, ...] = ()



def _radius_edges(pos: np.ndarray) -> list[tuple[int, int]]:
    """Directed radius-neighbour edge candidates (cutoff + max-32 nearest)."""
    n_atoms = int(pos.shape[0])
    if n_atoms < 2:
        return []
    difference = pos[:, None, :] - pos[None, :, :]
    distance = np.linalg.norm(difference, axis=-1)
    np.fill_diagonal(distance, np.inf)
    take = min(SPATIAL_MAX_NEIGHBORS, n_atoms - 1)
    order = np.argsort(distance, axis=1, kind="stable")[:, :take]
    edges: list[tuple[int, int]] = []
    for atom in range(n_atoms):
        for other in order[atom].tolist():
            if float(distance[atom, other]) <= SPATIAL_CUTOFF:
                edges.append((atom, int(other)))
    return edges


def build_frame(intent: IntentRecord, pos: np.ndarray, *,
                n_atoms: int) -> dict[str, np.ndarray]:
    """One frame's frozen F3 forward view (arrays keyed by frozen names)."""
    if len(intent.atoms) != n_atoms:
        raise ExportError(
            "EXPORT_ATOM_COUNT",
            f"{intent.curve_id}: intent atoms {len(intent.atoms)} != curve "
            f"n_atoms {n_atoms}")
    z = np.asarray(intent.atoms, dtype=np.int64)
    bonds = set(intent.orders)
    radius = _radius_edges(pos)
    directed: list[tuple[int, int]] = []
    for i, j in sorted(bonds):
        directed.extend(((i, j), (j, i)))
    existing = set(directed)
    for edge in radius:
        if edge not in existing:
            existing.add(edge)
            directed.append(edge)
    if directed:
        index = np.asarray(directed, dtype=np.int64)
        distance = np.linalg.norm(pos[index[:, 0]] - pos[index[:, 1]], axis=-1)
    else:
        distance = np.zeros(0)
    centers = _rbf_centers()
    rbf = np.exp(-0.5 * ((distance[:, None] - centers[None, :])
                         / RBF_SIGMA) ** 2) if distance.size else \
        np.zeros((0, N_RBF))
    edge_attr = np.zeros((len(directed), EDGE_PACK_DIM), dtype=np.float32)
    if directed:
        edge_attr[:, :N_RBF] = rbf
        edge_attr[:, EDGE_PACK_IS_SPATIAL] = [
            1.0 if (min(s, d), max(s, d)) not in bonds else 0.0
            for s, d in directed]
        for row, (s, d) in enumerate(directed):
            pair = (min(s, d), max(s, d))
            b_src, b_tgt = intent.orders.get(pair, (0.0, 0.0))
            edge_attr[row, EDGE_PACK_COVALENT] = (
                1.0 if pair in bonds else 0.0)
            edge_attr[row, EDGE_PACK_AROMATIC] = (
                1.0 if (abs(b_src - 1.5) < 1e-6 or abs(b_tgt - 1.5) < 1e-6)
                else 0.0)
            edge_attr[row, EDGE_PACK_B_MIN] = min(b_src, b_tgt)
            edge_attr[row, EDGE_PACK_B_MAX] = max(b_src, b_tgt)
    b_src = np.zeros(len(directed), dtype=np.float32)
    b_tgt = np.zeros(len(directed), dtype=np.float32)
    delta = np.zeros(len(directed), dtype=np.float32)
    for row, (s, d) in enumerate(directed):
        pair = (min(s, d), max(s, d))
        bs, bt = intent.orders.get(pair, (0.0, 0.0))
        b_src[row], b_tgt[row] = bs, bt
        delta[row] = float(intent.delta_b.get(pair, 0.0))
    abs_delta = np.abs(delta)
    is_changed = (abs_delta > 0.0).astype(np.float32)
    key_atoms: set[int] = set()
    for (i, j), value in intent.delta_b.items():
        if value != 0.0:
            key_atoms.update((i, j))
    for pair in intent.cv_coordinates:
        key_atoms.update((int(pair[0]), int(pair[1])))
    key_rows = np.asarray(sorted(key_atoms), dtype=np.int64)
    changed = sorted(pair for pair, value in intent.delta_b.items()
                     if value != 0.0)
    pair_index = np.asarray([[i, j] for i, j in changed],
                            dtype=np.int64).reshape((-1, 2)).T \
        if changed else np.zeros((2, 0), dtype=np.int64)
    role = np.zeros((n_atoms, 3), dtype=np.float32)
    role[:, 2] = 1.0
    deg_k = np.zeros(n_atoms, dtype=np.float32)
    for i, j, value in ((i, j, intent.delta_b[(i, j)]) for i, j in changed):
        deg_k[i] += 1.0
        deg_k[j] += 1.0
        if value < 0:
            role[i, 0] = 1.0
            role[j, 0] = 1.0
        else:
            role[i, 1] = 1.0
            role[j, 1] = 1.0
    role[key_rows, 2] = np.where(
        role[key_rows, :2].sum(axis=1) > 0, 0.0, 1.0)
    is_key = np.zeros(n_atoms, dtype=np.float32)
    is_key[key_rows] = 1.0
    cv = np.zeros(CV_MAX, dtype=np.float32)
    cv_pairs = sorted((min(i, j), max(i, j)) for i, j in intent.cv_coordinates)
    if intent.cv_target_deltas:
        cv[:min(CV_MAX, len(intent.cv_target_deltas))] = \
            intent.cv_target_deltas[:CV_MAX]
    else:
        for index, pair in enumerate(cv_pairs[:CV_MAX]):
            cv[index] = -intent.delta_b.get(pair, 0.0)
    signed = float(np.sign(cv[0]))
    edge_index = np.asarray([list(e) for e in directed], dtype=np.int64).T \
        if directed else np.zeros((2, 0), dtype=np.int64)
    return {
        "z": z, "pos": pos.astype(np.float32),
        "graph_index": np.zeros(n_atoms, dtype=np.int64),
        "is_key": is_key, "degK": deg_k,
        "intent_role": role,
        "edge_index": edge_index.reshape(2, -1),
        "edge_attr": edge_attr,
        "b_src": b_src, "b_tgt": b_tgt, "delta_b_intent": delta,
        "abs_delta": abs_delta, "is_changed": is_changed,
        "cv_target_delta": cv.reshape(1, CV_MAX),
        "signed_intent": np.asarray([signed], dtype=np.float32),
        "key_index": key_rows,
        "pair_index": pair_index,
    }
