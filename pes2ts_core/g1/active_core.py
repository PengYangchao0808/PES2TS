"""Active-core selector for the V7.0 RP-RL episode (frozen signature).

The *active core* ``A(H)`` is the union of every atom that appears in at least
one F/B/O bond edit of the reaction edit graph ΔG.  It becomes the fixed
``active_mask`` of an episode: exactly those positions carry Gaussian action
components; everything else is a spectator with zero action.

G1 edit graphs live in **map space**: :class:`pes2ts_core.g1.reaction_edit_graph.ReactionEdit`
``pair`` holds atom-map ids, not positions.  Positions are bound by the
frozen atom order of the episode geometry.  This module accepts either

* a :class:`~pes2ts_core.g1.reaction_edit_graph.ReactionEditGraph` *carrying* a
  binding (duck-typed attribute ``map_to_position`` / ``atom_map_ids`` /
  ``maps`` / ``atoms``), or
* a plain mapping with ``edits`` (records using ``pair`` / ``atom_map_ids`` /
  ``i``/``j``; a nested ``graph`` key is also honoured) and one of the same
  binding keys: ``map_to_position`` (``{map_id: position}``), or a
  position-ordered list ``atom_map_ids`` / ``maps`` / ``atom_map_order``
  (``maps[i]`` is the map id of position ``i``), or ReactionCase-style
  ``atoms`` (``[{"atom_map_id": ...}, ...]`` in position order).

A graph without a binding is a typed rejection (``MAP_BINDING_MISSING``):
G1 map numbers are usually 1-based, so an identity guess would silently shift
every core position.  Duplicate edges count once; the result is a deterministic
``bool[N]`` in position space.  Pure numpy, no torch, no I/O.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

from pes2ts_core.contracts.rp_actions import RPActionError
from pes2ts_core.contracts.rp_frozen import assert_frozen_signature

SCHEMA_VERSION: Final[str] = "pes2ts_rp_active_core_v1"

#: Mapping keys (in precedence order) that carry a position-ordered map list.
_ORDERED_KEYS: Final[tuple[str, ...]] = ("atom_map_ids", "atom_map_order", "maps", "atoms")
#: Mapping keys that carry an explicit ``{map_id: position}`` table.
_TABLE_KEYS: Final[tuple[str, ...]] = ("map_to_position", "position_by_map_id")
#: Edit-record keys carrying the two map ids of one edge.
_PAIR_KEYS: Final[tuple[str, ...]] = ("pair", "atom_map_ids", "atom_map_id_pair")


def _lookup(source: Any, names: Sequence[str]) -> Any:
    for name in names:
        if isinstance(source, Mapping):
            if name in source:
                return source[name]
        elif source is not None and hasattr(source, name):
            return getattr(source, name)
    return None


def _edit_records(reaction_graph: Any) -> list[Any]:
    """Return the raw edit records of any supported input shape."""
    edits = _lookup(reaction_graph, ("edits",))
    if edits is None:
        nested = _lookup(reaction_graph, ("graph",))
        if isinstance(nested, Mapping):
            edits = nested.get("edits")
    if edits is None:
        raise RPActionError("EDITS_MISSING", "reaction graph carries no 'edits' list")
    return list(edits)


def _edit_pair(edit: Any) -> tuple[int, int]:
    pair = _lookup(edit, _PAIR_KEYS)
    if pair is None and isinstance(edit, (tuple, list)) and len(edit) == 2:
        pair = edit
    if pair is None:
        first, second = _lookup(edit, ("i", "a")), _lookup(edit, ("j", "b"))
        if first is not None and second is not None:
            pair = (first, second)
    if pair is None or len(pair) != 2:
        raise RPActionError("EDIT_MALFORMED", f"edit record without an atom pair: {edit!r}")
    try:
        return int(pair[0]), int(pair[1])
    except (TypeError, ValueError) as exc:
        raise RPActionError("EDIT_MALFORMED", f"non-integer map ids in {pair!r}") from exc


def _position_table(reaction_graph: Any, atom_count: int) -> dict[int, int]:
    """Return ``{map_id: position}`` from whichever binding the input carries."""
    table = _lookup(reaction_graph, _TABLE_KEYS)
    if table is not None:
        if not isinstance(table, Mapping):
            raise RPActionError("MAP_BINDING_INVALID", "map_to_position must be a mapping")
        try:
            parsed = {int(k): int(v) for k, v in table.items()}
        except (TypeError, ValueError) as exc:
            raise RPActionError("MAP_BINDING_INVALID", "non-integer map binding") from exc
    else:
        ordered = _lookup(reaction_graph, _ORDERED_KEYS)
        if ordered is None:
            raise RPActionError(
                "MAP_BINDING_MISSING",
                "edit graph carries no atom-map -> position binding; pass a mapping with "
                "'map_to_position' or a position-ordered 'atom_map_ids'/'maps'/'atoms' list",
            )
        parsed = {}
        for position, entry in enumerate(ordered):
            map_id = entry.get("atom_map_id") if isinstance(entry, Mapping) else entry
            try:
                parsed[int(map_id)] = position
            except (TypeError, ValueError) as exc:
                raise RPActionError("MAP_BINDING_INVALID", "non-integer map binding") from exc
    positions = set(parsed.values())
    if any(p < 0 or p >= atom_count for p in positions):
        raise RPActionError("MAP_BINDING_INVALID", f"binding has positions outside [0,{atom_count})")
    if len(positions) != len(parsed):
        raise RPActionError("MAP_BINDING_INVALID", "two map ids bound to the same position")
    return parsed


def select_active_core(reaction_graph: Any, *, atom_count: int) -> np.ndarray:
    """Return the deterministic ``bool[N]`` active-core mask (frozen signature).

    Raises :class:`RPActionError` with ``ATOM_COUNT_INVALID`` (bad ``atom_count``),
    ``EDITS_MISSING``/``EDIT_MALFORMED`` (unusable graph), ``MAP_BINDING_MISSING``/
    ``MAP_BINDING_INVALID`` (no usable map->position binding), ``MAP_ID_UNBOUND``
    (an edit map id is not bound) or ``MASK_EMPTY`` (no atom in the core).
    """
    assert_frozen_signature(select_active_core, "select_active_core")
    if isinstance(atom_count, bool) or not isinstance(atom_count, (int, np.integer)) or atom_count <= 0:
        raise RPActionError("ATOM_COUNT_INVALID", f"atom_count must be a positive int, got {atom_count!r}")
    atom_count = int(atom_count)
    table = _position_table(reaction_graph, atom_count)
    core_maps: set[int] = set()
    for edit in _edit_records(reaction_graph):
        for map_id in _edit_pair(edit):
            if map_id not in table:
                raise RPActionError("MAP_ID_UNBOUND", f"edit map id {map_id} is not in the atom binding")
            core_maps.add(map_id)
    mask = np.zeros(atom_count, dtype=bool)
    if not core_maps:
        raise RPActionError("MASK_EMPTY", "reaction graph has no edit atoms: active core is empty")
    mask[sorted(table[m] for m in core_maps)] = True
    return mask


def active_core_payload(mask: np.ndarray) -> dict[str, Any]:
    """Return a JSON-safe, hashable description of an active-core mask."""
    arr = np.asarray(mask, dtype=bool)
    return {
        "schema_version": SCHEMA_VERSION,
        "n_atoms": int(arr.shape[0]),
        "active_positions": sorted(int(i) for i in np.flatnonzero(arr)),
    }


__all__ = [
    "SCHEMA_VERSION",
    "active_core_payload",
    "select_active_core",
]
