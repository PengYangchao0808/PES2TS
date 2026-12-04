"""V7.0 RP run inputs: ``pes2ts_data.ingest.rp_inputs`` (builder) + ``pes2ts_data.readers.rp_inputs``.

Synthetic mini idx_v2 / forward-view / geometry-pack / quality-table fixtures in
``tmp_path``; the real datastore is never touched.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from pes2ts_core.contracts.rp_actions import RPPhysicalStateV1
from pes2ts_data.ingest.rp_inputs import build_rp_inputs
from pes2ts_data.readers.rp_inputs import RPInputsError, edits_sha256, load_rp_inputs

Z = [6, 1, 8, 1]                      # C H O H ; edits: (0,1) breaks, (2,3) forms
N_NODES, TS = 5, 2
FWD_EDITS = [[0, 1, -1.0, 1.0, 0.0], [2, 3, 1.0, 0.0, 1.0]]   # reactant -> product intent
REV_EDITS = [[0, 1, 1.0, 0.0, 1.0], [2, 3, -1.0, 1.0, 0.0]]
R_XYZ = np.array([[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 0.0, 2.5]])
P_XYZ = np.array([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 0.0, 0.98]])
CURVES = {"RXN_A": {}, "RXN_EMPTY": {"empty": True}, "RXN_NOQUALITY": {}, "RXN_CHARGED": {"charge": 0, "multiplicity": 1}}
SPLIT = {"interaction_train": ["RXN_A", "RXN_EMPTY"], "checkpoint_select": ["RXN_NOQUALITY", "RXN_CHARGED"]}


def _frame_geometry() -> np.ndarray:
    """Nodes 0..4 linearly interpolate reactant -> product (node 2 = TS)."""
    t = np.linspace(0.0, 1.0, N_NODES)[:, None, None]
    return R_XYZ[None] * (1.0 - t) + P_XYZ[None] * t


def _write_store(root: Path, *, empty_core: bool = False, drop_quality: bool = False) -> Path:
    memmap = root / "memmap"
    memmap.mkdir(parents=True)
    idx = root / "idx_v2"
    (idx / "label_curves").mkdir(parents=True)
    (idx / "samples").mkdir(parents=True)
    (idx / "labels_ep").mkdir(parents=True)
    (root / "geom").mkdir()
    curves, curve_ids, positions, direction = [], [], [], []
    node_off, edge_off, event_off, zs, pos, e_idx, b_src, b_tgt, delta, cv, pair_idx = [0], [0], [0], [], [], [], [], [], [], [], []
    coords, geom_curves, offset = [], {}, 0
    frame0 = 0
    for cid, extra in CURVES.items():
        curve_ids.append(cid)
        curves.append({"atomic_numbers": Z, "n_nodes": N_NODES, "endpoint_a": 0, "endpoint_b": N_NODES - 1,
                       "ts_index": TS, "has_energy": True, **extra})
        geom_curves[cid] = {"n_atoms": len(Z), "n_nodes": N_NODES, "offset": offset}
        xyz = _frame_geometry()
        coords.append(xyz.reshape(-1, 3))
        offset += len(Z) * N_NODES
        for node in range(N_NODES):
            reverse = node < TS
            edits = REV_EDITS if reverse else FWD_EDITS
            if cid == "RXN_EMPTY":
                edits = []
            n0 = len(zs)
            zs.extend(Z)
            pos.extend(xyz[node].astype(np.float32).tolist())
            edges = [(a, b) for a, b in ((0, 1), (1, 0), (2, 3), (3, 2), (0, 2), (2, 0))]
            for a, b in edges:
                e = next((x for x in edits if {x[0], x[1]} == {a, b}), None)
                e_idx.append([n0 + a, n0 + b])
                b_src.append(e[3] if e else 0.0)
                b_tgt.append(e[4] if e else 0.0)
                delta.append(e[2] if e else 0.0)
            by_pair = {(e[0], e[1]): e[2] for e in edits}
            cv.append([-by_pair.get(p, 0.0) for p in ((0, 1), (2, 3))] + [0.0, 0.0])
            for e in edits:
                pair_idx.append([n0 + e[0], n0 + e[1]])
            positions.append(frame0 + node)
            direction.append(2 if reverse else 1)
            node_off.append(len(zs))
            edge_off.append(len(e_idx))
            event_off.append(len(pair_idx))
        frame0 += N_NODES
    arr = {"positions": positions, "direction": direction, "node_offsets": node_off, "edge_offsets": edge_off,
           "event_offsets": event_off, "z": zs, "pos": pos, "b_src": b_src, "b_tgt": b_tgt,
           "delta_b_intent": delta, "cv_target_delta": cv}
    for name, values in arr.items():
        np.save(memmap / f"{name}.npy", np.asarray(values, dtype=np.int64 if name in ("positions", "direction", "node_offsets", "edge_offsets", "event_offsets", "z") else np.float32))
    np.save(memmap / "edge_index.npy", np.asarray(e_idx, dtype=np.int64).T)
    np.save(memmap / "pair_index.npy", np.asarray(pair_idx, dtype=np.int64).T.reshape(2, -1))
    (memmap / "forward_memmap_manifest.json").write_text("{}", encoding="utf-8")
    (memmap / "forward_shards_manifest.json").write_text("{}", encoding="utf-8")
    n_total = frame0
    (idx / "curves.json").write_text(json.dumps({
        "schema": "v53mp_idx_v2", "binding": {"n_curves": len(CURVES), "n_intents": 0, "n_samples": 0},
        "curve_ids": curve_ids, "curves": curves, "files": {}}), encoding="utf-8")
    np.save(idx / "label_curves/q_canonical.npy", np.linspace(-1, 1, n_total).astype(np.float32))
    np.save(idx / "label_curves/arc_s.npy", np.zeros(n_total, dtype=np.float32))
    np.save(idx / "label_curves/offsets.npy", np.arange(0, n_total + 1, N_NODES))
    np.save(idx / "samples/curve_idx.npy", np.zeros(0, dtype=np.int64))
    np.save(idx / "labels_ep/ts_row.npy", np.zeros(0, dtype=np.int8))
    np.save(idx / "labels_ep/d_key_ts_ep.npy", np.zeros(0, dtype=np.float32))
    np.save(root / "geom/coords.f64.npy", np.concatenate(coords))
    (root / "geom/curve_offsets.json").write_text(json.dumps({
        "schema": "v53mp_geom_pack_v1", "binding": {"coords_sha256": "0" * 64}, "curves": geom_curves}), encoding="utf-8")
    rows = [r for r in CURVES if r != "RXN_NOQUALITY"] if not drop_quality else []
    note = json.dumps({"endpoint_sides": {"endpoint_0": "R", "endpoint_1": "P"},
                       "orientation": {"g1_orientation": "P_first"}})
    with (root / "curve_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["curve_id", "quality_status", "quality_score", "note"])
        writer.writerows([cid, "ok", 1.0, note] for cid in rows)
    return memmap


def _build(tmp_path: Path, **kw) -> dict:
    root = tmp_path / "data"
    memmap = _write_store(root)
    return build_rp_inputs(list(CURVES), SPLIT, out_dir=tmp_path / "out", idx_root=root / "idx_v2",
                           memmap_dir=memmap, geom_dir=root / "geom", quality_csv=root / "curve_quality.csv",
                           coverage_parquet=tmp_path / "missing.parquet", **kw)


def _rows(manifest: dict) -> dict:
    return {r["curve_id"]: r for r in manifest["rows"]}


def test_empty_core_and_unresolved_skipped_with_reason(tmp_path: Path) -> None:
    m = _build(tmp_path)
    reasons = {s["curve_id"]: s["reason"] for s in m["skipped"]}
    assert reasons == {"RXN_EMPTY": "empty_core", "RXN_NOQUALITY": "reactant_endpoint_unresolved"}
    assert m["schema"] == "pes2ts_rp_inputs_v1"
    assert m["counts"]["resolved"] == 2 and m["counts"]["skipped"] == 2
    assert m["counts"]["skip_reasons"] == {"empty_core": 1, "reactant_endpoint_unresolved": 1}
    assert m["counts"]["by_role"] == {"checkpoint_select": 1, "interaction_train": 1}


def test_edits_sha256_is_stable_and_binds_the_start_state(tmp_path: Path) -> None:
    a, b = _rows(_build(tmp_path / "a")), _rows(_build(tmp_path / "b"))
    assert a.keys() == b.keys() == {"RXN_A", "RXN_CHARGED"}
    for cid in a:
        assert a[cid]["edits_sha256"] == b[cid]["edits_sha256"] == edits_sha256(FWD_EDITS)
        assert a[cid]["atom_order_sha256"] == b[cid]["atom_order_sha256"]
        assert a[cid]["start_node_index"] == 0 and a[cid]["direction"] == "forward"
        assert a[cid]["start_branch_direction"] == "reverse" and a[cid]["n_active"] == 4
    assert edits_sha256(REV_EDITS) != edits_sha256(FWD_EDITS)


def test_round_trip_through_load_rp_inputs(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _build(tmp_path)
    states, intents = load_rp_inputs(out, charge_multiplicity_fallback=(0, 1))
    assert {s.reaction_id for s in states} == set(intents) == {"RXN_A", "RXN_CHARGED"}
    s0 = next(s for s in states if s.reaction_id == "RXN_A")
    assert isinstance(s0, RPPhysicalStateV1)
    assert np.allclose(s0.xyz, R_XYZ) and s0.step_id == 0 and s0.atomic_numbers == tuple(Z)
    assert s0.active_mask == (True,) * 4 and s0.reaction_graph_ref == edits_sha256(FWD_EDITS)
    assert s0.budget_remaining is not None and s0.budget_remaining.steps == 48
    assert s0.physics_quality == "UNOBSERVED" and s0.policy_version == "uninitialized"
    intent = intents[s0.reaction_id]
    assert intent.direction == "forward" and intent.delta_b == {(0, 1): -1.0, (2, 3): 1.0}
    assert intent.orders == {(0, 1): (1.0, 0.0), (2, 3): (0.0, 1.0)}
    assert intent.cv_coordinates == ((0, 1), (2, 3)) and intent.cv_target_deltas == (1.0, -1.0)
    train_only, _ = load_rp_inputs(out, roles=("interaction_train",), charge_multiplicity_fallback=(0, 1))
    assert [s.reaction_id for s in train_only] == ["RXN_A"]
    with pytest.raises(RPInputsError, match="SEALED_CONFIRM"):
        load_rp_inputs(out, roles=("confirm",))


def test_charge_null_is_recorded_with_reason_and_never_invented(tmp_path: Path) -> None:
    m = _build(tmp_path)
    assert m["charge_multiplicity_source"] == "idx_v2_curve_metadata"   # no assumption passed
    rows = _rows(m)
    assert rows["RXN_A"]["charge"] is None and rows["RXN_A"]["multiplicity"] is None
    assert rows["RXN_A"]["charge_multiplicity_reason"] == "idx_v2_curve_metadata_has_no_charge_multiplicity"
    assert rows["RXN_CHARGED"]["charge"] == 0 and rows["RXN_CHARGED"]["multiplicity"] == 1
    assert rows["RXN_CHARGED"]["charge_multiplicity_reason"] is None
    states, intents = load_rp_inputs(tmp_path / "out")          # no fallback: unknown -> excluded
    assert [s.reaction_id for s in states] == ["RXN_CHARGED"] and set(intents) == {"RXN_CHARGED"}
    assert states[0].charge == 0 and states[0].multiplicity == 1


def test_explicit_charge_assumption_is_recorded_never_silent(tmp_path: Path) -> None:
    m = _build(tmp_path / "assumed", assume_charge_multiplicity=(0, 1))
    rows = _rows(m)
    assert m["charge_multiplicity_source"] == "mixed"                     # RXN_A assumed, RXN_CHARGED from idx_v2
    assert m["counts"]["charge_multiplicity_assumed"] == 1 and m["counts"]["charge_available"] == 2
    assert rows["RXN_A"]["charge"] == 0 and rows["RXN_A"]["multiplicity"] == 1
    assert rows["RXN_A"]["charge_multiplicity_assumed"] is True
    assert rows["RXN_A"]["charge_multiplicity_reason"] is None
    assert rows["RXN_CHARGED"]["charge_multiplicity_assumed"] is False   # came from idx_v2 metadata
    states, _ = load_rp_inputs(tmp_path / "assumed/out")                 # no fallback needed: declared assumption
    assert len(states) == 2 and all(s.charge == 0 and s.multiplicity == 1 for s in states)


def test_corrupt_inputs_are_refused(tmp_path: Path) -> None:
    _build(tmp_path)
    path = tmp_path / "out/inputs.npz"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(RPInputsError, match="INPUTS_SHA_MISMATCH"):
        load_rp_inputs(tmp_path / "out", charge_multiplicity_fallback=(0, 1))


def test_intent_is_build_frame_compatible(tmp_path: Path) -> None:
    build_frame = pytest.importorskip("pes2ts_v5.data.forward_view_build").build_frame
    _build(tmp_path)
    states, intents = load_rp_inputs(tmp_path / "out", charge_multiplicity_fallback=(0, 1))
    s0 = next(s for s in states if s.reaction_id == "RXN_A")
    view = build_frame(intents[s0.reaction_id], s0.xyz.astype(np.float32), n_atoms=s0.n_atoms)
    assert view["pair_index"].tolist() == [[0, 2], [1, 3]]
    assert np.flatnonzero(view["is_changed"]).size == 4        # both directions of the two edits
    assert view["cv_target_delta"].tolist() == [[1.0, -1.0, 0.0, 0.0]]
