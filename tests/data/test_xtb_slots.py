"""Synthetic stage-2 slot tests for the V6.1 ecg11 sidecar (no real datastore).

Builds a tiny stage-1 feature store, writes a slot directory in the engine-zone
``pos_<idx>.npz`` contract (mirrored in :mod:`pes2ts_data.readers.xtb_slots`) and
checks the Fp/Fk/Fe hot-tensor physics, compression and mask semantics.  These
tests are independent of ``pes2ts_v5`` (no engine-zone import).
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from pes2ts_data.readers import xtb_features as fx
from pes2ts_data.readers import xtb_slots as slots

N_ATOMS = 3
S = 4
FORCE = np.array([
    [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # physical-zero frame
    [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 0.0]],
], dtype=np.float32)
COORDS = np.tile(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32),
                 (S, 1, 1))
FORCE_VALID = np.array([True, True, True, False])
POSITIONS = np.arange(100, 100 + S, dtype=np.int64)
FK_SCALE = 2.0
E_SCALE = 0.5


def _toy_store(tmp_path):
    arrays = {
        "positions": POSITIONS,
        "delta_energy": np.zeros((S, 1), np.float32),
        "energy_ev_current": np.zeros((S, 1), np.float32),
        "force_offsets": np.arange(0, N_ATOMS * S + 1, N_ATOMS, dtype=np.int64),
        "force_ev_per_angstrom": FORCE.reshape(S * N_ATOMS, 3),
        "force_valid": FORCE_VALID,
        "key_offsets": np.zeros(S + 1, np.int64),
        "event_offsets": np.zeros(S + 1, np.int64),
        "force_key": np.zeros((0, 8), np.float32),
        "force_key_mask": np.zeros((0, 8), bool),
        "force_event": np.zeros((0, 1), np.float32),
        "force_event_mask": np.zeros(0, bool),
        "force_env": np.zeros((S, 1), np.float32),
        "x0_global_frame_id": np.full(S, -1, np.int64),
        "x0_frame_key": np.array([b"f" * 64] * S, dtype="S64"),
        "x0_energy_ev": np.zeros((S, 1), np.float32),
        "x0_binding_rule": np.ones(S, np.uint8),
        "intent_direction": np.zeros(S, np.uint8),
        "mask_E": np.ones(S, bool),
        "mask_Fp": np.zeros(S, bool),
        "mask_Fk": np.zeros(S, bool),
        "mask_Fe": np.zeros(S, bool),
    }
    coverage = pa.table({
        "position": pa.array(POSITIONS),
        "crg_id": pa.array([f"RXN_{i}" for i in range(S)]),
        "has_E": pa.array(np.ones(S, bool)),
    })
    norm = {seed: {"schema": "v61_xtb_normalization_v1", "seed": seed,
                   "channels": {"E": {"scale": E_SCALE, "status": "ok"},
                                "Fk_norm": {"scale": FK_SCALE, "status": "ok"}}}
            for seed in (17, 29, 43)}
    manifest = {"matrix_id": "eg11", "groups": ["E", "Fp", "Fk", "Fe"]}
    return fx.write_feature_store(tmp_path / "cache", "toy_stage1", arrays, coverage, norm, manifest)


def _slot_entry(position: int, *, sign: float = 1.0, swap: bool = False) -> dict:
    """K=2 key atoms (0,1), one event (0,1) with r = x[j]-x[i], env atom 2."""
    i, j = (1, 0) if swap else (0, 1)
    basis = np.zeros((2, 7, 3), np.float32)
    mask = np.zeros((2, 7), bool)
    for k in range(2):
        for b in range(3):
            basis[k, b] = np.eye(3)[b]
            mask[k, b] = True
    frame = (int(position) - POSITIONS[0]) % S
    arrays = {
        "key_node_rows": np.array([0, 1], np.int64),
        "key_atomic_numbers": np.array([6, 8], np.int64),
        "key_positions": COORDS[frame, :2].astype(np.float32),
        "event_pair_key_slots": np.array([[min(i, j), max(i, j)]], np.int64),
        "event_pair_node_rows": np.array([[i, j]], np.int64),
        "event_sign": np.array([sign], np.float32),
        "event_delta_b": np.array([-1.0], np.float32),
        "event_offsets": (COORDS[frame, j] - COORDS[frame, i]).astype(np.float32)[None],
        "key_basis": basis,
        "key_basis_mask": mask,
        "key_graph_index": np.zeros(2, np.int64),
        "slot_n_keys": np.asarray(2, np.int64),
        "slot_n_events": np.asarray(1, np.int64),
    }
    return {"position": int(position), "arrays": arrays, "clr": "", "split": "pool"}


def _toy_slots(tmp_path, entries=None):
    entries = entries or [_slot_entry(int(p)) for p in POSITIONS]
    return slots.write_slot_directory(tmp_path / "slots", entries,
                                      contract=slots.slot_manifest_template(
                                          store_build_id="toy_stage1", source="test",
                                          n_positions=S))


def test_slot_manifest_and_file_roundtrip(tmp_path):
    root = _toy_slots(tmp_path)
    doc = slots.load_slot_manifest(root)
    assert doc["schema"] == slots.SLOT_SCHEMA and len(doc["rows"]) == S
    arrays = slots.load_slot_file(root / doc["rows"][0]["file"])
    assert set(slots.NPZ_ARRAY_NAMES) <= set(arrays)
    assert int(np.asarray(arrays["slot_n_keys"]).reshape(-1)[0]) == 2
    with pytest.raises(slots.SlotError):
        slots.load_slot_manifest(tmp_path / "missing")


def test_slot_positions_must_exist_in_store(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    _toy_slots(tmp_path, [_slot_entry(999)])
    with pytest.raises(slots.SlotError):
        slots.build_hot_tensors(store, tmp_path / "slots", seed=17)


def test_fp_projects_original_force_then_asinh(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    out = slots.build_hot_tensors(store, _toy_slots(tmp_path), seed=17,
                                  scales={"Fp": 2.0, "Fe": 1.0})
    fp = np.asarray(out["arrays"]["force_event"])[:, 0]
    # frame0: (F0-F1).unit(x1-x0)/2 = (3,0,0).(1,0,0)/2 = 1.5
    assert fp[0] == pytest.approx(np.arcsinh(1.5 / 2.0), rel=1e-6)
    assert fp[1] == 0.0  # physical zero force stays zero
    assert out["arrays"]["mask_Fp"][0] and out["arrays"]["mask_Fp"][1]
    assert not out["arrays"]["mask_Fp"][3]  # invalid frame masked


def test_fp_i_j_swap_invariance_with_same_sign(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    base = slots.build_hot_tensors(store, _toy_slots(tmp_path), seed=17,
                                   scales={"Fp": 2.0, "Fe": 1.0})
    swapped = _toy_slots(tmp_path, [_slot_entry(int(p), swap=True) for p in POSITIONS])
    alt = slots.build_hot_tensors(store, swapped, seed=17, scales={"Fp": 2.0, "Fe": 1.0})
    np.testing.assert_allclose(np.asarray(alt["arrays"]["force_event"]),
                               np.asarray(base["arrays"]["force_event"]), rtol=1e-6, atol=0)
    signed = _toy_slots(tmp_path, [_slot_entry(int(p), sign=-1.0) for p in POSITIONS])
    flipped = slots.build_hot_tensors(store, signed, seed=17, scales={"Fp": 2.0, "Fe": 1.0})
    np.testing.assert_allclose(np.asarray(flipped["arrays"]["force_event"]),
                               -np.asarray(base["arrays"]["force_event"]), rtol=1e-6, atol=0)


def test_fk_matches_norm_compressed_force_and_basis_projections(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    out = slots.build_hot_tensors(store, _toy_slots(tmp_path), seed=17)
    hot = np.asarray(out["arrays"]["force_key"])
    assert hot.shape == (2 * S, 9)
    compressed = fx.radial_compression(FORCE[0, :2], FK_SCALE)
    assert hot[0, 0] == pytest.approx(np.linalg.norm(compressed[0]), rel=1e-6)
    assert hot[0, 1] == pytest.approx(compressed[0, 0], rel=1e-6)  # basis ch1 = +x
    assert hot[0, 2] == pytest.approx(compressed[0, 1], rel=1e-6)  # basis ch2 = +y
    assert hot[0, 3] == pytest.approx(compressed[0, 2], rel=1e-6)  # basis ch3 = +z
    kmask = np.asarray(out["arrays"]["force_key_mask"])
    assert kmask[0, 0] and kmask[0, 1]
    assert not kmask[0, 4]  # zero basis channel masked\n    assert not kmask[0, 8]  # channel-0 placeholder stays masked (u0/a_ref)
    assert out["data_side_fk_width"] == 9 and out["ch0_requires_u0"] is True


def test_fe_env_rms_then_asinh_and_masks(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    out = slots.build_hot_tensors(store, _toy_slots(tmp_path), seed=17,
                                  scales={"Fp": 1.0, "Fe": 1.0})
    fe = np.asarray(out["arrays"]["force_env"])[:, 0]
    # env = atom 2 only; frame0 atom2 force = 0 -> asinh(0)=0, mask true
    assert fe[0] == 0.0 and out["arrays"]["mask_Fe"][0]
    assert not out["arrays"]["mask_Fe"][3]
    # frame2: atom2 force = 0 too; frame3 invalid -> zero
    assert fe[3] == 0.0


def test_masked_entries_exact_zero_finite_and_physical_zero_mask(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    out = slots.build_hot_tensors(store, _toy_slots(tmp_path), seed=17)
    fp = np.asarray(out["arrays"]["force_event"])
    assert fp[1, 0] == 0.0 and out["arrays"]["force_event_mask"][1]  # true zero keeps mask
    assert fp[3, 0] == 0.0 and not out["arrays"]["force_event_mask"][3]  # disabled -> exact zero
    assert np.isfinite(np.asarray(out["arrays"]["force_key"])).all()
    assert np.isfinite(np.asarray(out["arrays"]["force_env"])).all()
    assert np.asarray(out["arrays"]["key_offsets"]).dtype == np.int64
    assert np.asarray(out["arrays"]["key_offsets"]).shape == (S + 1,)


def test_sparse_slot_coverage_leaves_other_positions_masked(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    _toy_slots(tmp_path, [_slot_entry(int(POSITIONS[0]))])
    out = slots.build_hot_tensors(store, tmp_path / "slots", seed=17)
    assert out["slot_positions"] == 1
    assert out["arrays"]["mask_Fp"].tolist() == [True, False, False, False]
    offsets = np.asarray(out["arrays"]["key_offsets"])
    assert offsets.tolist() == [0, 2, 2, 2, 2]
    assert np.asarray(out["arrays"]["force_event"]).shape == (1, 1)
    assert not out["arrays"]["mask_Fe"][2]


def test_empty_slot_publication_builds_zero_arrays(tmp_path):
    store = fx.load_feature_store(_toy_store(tmp_path))
    root = tmp_path / "empty_slots"
    root.mkdir()
    (root / "slots_manifest.json").write_text(
        '{"schema": "pes2ts_v6_dual_decoder_slots_v1", "rows": []}', encoding="utf-8")
    with pytest.raises(slots.SlotError):
        slots.build_hot_tensors(store, root, seed=17)
