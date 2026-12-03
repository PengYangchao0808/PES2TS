"""Active-core selector (g1/active_core.py): frozen signature, bindings, determinism."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pes2ts_core.contracts.rp_actions import RPActionError
from pes2ts_core.contracts.rp_frozen import assert_frozen_signature
from pes2ts_core.g1.active_core import active_core_payload, select_active_core
from pes2ts_core.g1.reaction_edit_graph import ReactionEdit, ReactionEditGraph
from tests.kernel.rp_fixtures import MINIMAL_ACTIVE_MASK, MINIMAL_EDITS

MAPS = [10, 11, 12, 13]  # position-ordered map ids (1-based style, not positions)


def _plain(**extra):
    edits = [{"pair": [10, 11], "edit_kind": "broken"}, {"pair": [10, 12], "edit_kind": "formed"}]
    return {"edits": edits, "maps": list(MAPS), **extra}


def test_frozen_signature_and_minimal_fixture_mask() -> None:
    assert_frozen_signature(select_active_core, "select_active_core")
    mask = select_active_core(_plain(), atom_count=4)
    assert mask.dtype == bool and mask.shape == (4,)
    assert tuple(mask.tolist()) == MINIMAL_ACTIVE_MASK


def test_mapping_input_with_explicit_table_and_reaction_case_atoms() -> None:
    graph = {"edits": [{"atom_map_ids": [13, 11]}], "map_to_position": {11: 0, 13: 3, 10: 1, 12: 2}}
    assert select_active_core(graph, atom_count=4).tolist() == [True, False, False, True]
    case = {"edits": [{"kind": "break", "atom_map_ids": [12, 10]}],
            "atoms": [{"atom_map_id": 10}, {"atom_map_id": 11}, {"atom_map_id": 12}, {"atom_map_id": 13}]}
    assert select_active_core(case, atom_count=4).tolist() == [True, False, True, False]


def test_g1_reaction_edit_graph_object_with_binding_attribute() -> None:
    edits = tuple(ReactionEdit(pair=(10, 11), elements=("H", "C"), r_bond_order=1.0, p_bond_order=None,
                               edit_kind="broken", aromatic_region=None) for _ in range(2))
    edits = (edits[0], ReactionEdit(pair=(10, 12), elements=("H", "H"), r_bond_order=None, p_bond_order=1.0,
                                    edit_kind="formed", aromatic_region=None),
             ReactionEdit(pair=(11, 10), elements=("C", "H"), r_bond_order=1.0, p_bond_order=None,
                          edit_kind="broken", aromatic_region=None))  # duplicate edge (reversed)
    graph = ReactionEditGraph(edits=edits, edit_counts={"broken": 2, "formed": 1}, edit_components=((10, 11, 12),),
                              connectivity_edit_components=((10, 11, 12),), edit_cycle_rank=1,
                              edit_degree={10: 3, 11: 2, 12: 1}, center_atoms=(10, 11), atom_events=(),
                              atom_attribute_changes=())
    bare = select_active_core(SimpleNamespace(edits=graph.edits, atom_map_ids=MAPS), atom_count=4)
    assert bare.tolist() == list(MINIMAL_ACTIVE_MASK)  # duplicates counted once
    with pytest.raises(RPActionError) as exc:
        select_active_core(graph, atom_count=4)
    assert exc.value.code == "MAP_BINDING_MISSING"


def test_deterministic_payload_and_error_codes() -> None:
    a = select_active_core(_plain(), atom_count=4)
    b = select_active_core(_plain(maps=list(MAPS)), atom_count=4)
    assert np.array_equal(a, b)
    assert active_core_payload(a)["active_positions"] == [0, 1, 2]
    with pytest.raises(RPActionError, match="MASK_EMPTY"):
        select_active_core({"edits": [], "maps": MAPS}, atom_count=4)
    with pytest.raises(RPActionError) as exc:
        select_active_core({"edits": [{"pair": [10, 99]}], "maps": MAPS}, atom_count=4)
    assert exc.value.code == "MAP_ID_UNBOUND"
    with pytest.raises(RPActionError) as exc:
        select_active_core({"edits": [{"pair": [10, 11]}]}, atom_count=4)
    assert exc.value.code == "MAP_BINDING_MISSING"
    with pytest.raises(RPActionError) as exc:
        select_active_core(_plain(), atom_count=0)
    assert exc.value.code == "ATOM_COUNT_INVALID"
    assert select_active_core({"graph": {"edits": [{"i": 10, "j": 11}]}, "maps": MAPS}, atom_count=4).tolist() == [
        True, True, False, False]


def test_edit_records_from_minimal_fixture_shapes() -> None:
    edits = [{"pair": [MAPS[i], MAPS[j]], "edit_kind": kind} for kind, (i, j) in MINIMAL_EDITS]
    assert select_active_core({"edits": edits, "atom_map_order": MAPS}, atom_count=4).tolist() == list(MINIMAL_ACTIVE_MASK)
    with pytest.raises(RPActionError) as exc:
        select_active_core({"edits": [{"edit_kind": "broken"}], "maps": MAPS}, atom_count=4)
    assert exc.value.code == "EDIT_MALFORMED"
    with pytest.raises(RPActionError) as exc:
        select_active_core({"maps": MAPS}, atom_count=4)
    assert exc.value.code == "EDITS_MISSING"
