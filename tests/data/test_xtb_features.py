"""Synthetic tests for the V6.1 xTB QC feature sidecar (no real datastore needed).

Covers unit conversion, channel math (E/Fp/Fk/Fe), mask semantics, CRG
equal-weight normalization, zero-leakage guards and the versioned memmap store.
"""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pytest

from pes2ts_data.readers import xtb_features as fx
from pes2ts_data.splits.policy import SplitViolation

# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


def test_force_conversion_constant_and_sign():
    grad = np.array([1.0, 0.0, 0.0, -0.5, 0.25, 0.0], dtype=np.float32)
    force = fx.force_from_gradient(grad)
    assert force.shape == (2, 3) and force.dtype == np.float32
    assert force[0, 0] == pytest.approx(-51.4220674763, rel=0, abs=1e-6)
    assert force[0, 0] == pytest.approx(fx.FORCE_CONV, rel=1e-7)
    assert force[1, 0] == pytest.approx(0.5 * 51.4220674763, rel=1e-6)
    assert force.dtype == np.float32


def test_force_conversion_rejects_non_3n():
    with pytest.raises(fx.XtbFeatureError) as excinfo:
        fx.force_from_gradient(np.zeros(5))
    assert excinfo.value.code == "GRADIENT_SHAPE"


def test_delta_energy_uses_float64_difference_then_float32():
    e_now, e_x0 = -31.783974, -31.785525
    out = fx.delta_energy_ev(e_now, e_x0)
    expected = np.float32(27.211386245988 * (np.float64(e_now) - np.float64(e_x0)))
    assert out.dtype == np.float32 and out.shape == (1,)
    assert out[0] == expected
    assert float(out[0]) == pytest.approx(27.211386245988 * (e_now - e_x0), rel=1e-7)


# ---------------------------------------------------------------------------
# Radial compression and channel math
# ---------------------------------------------------------------------------


def test_radial_compression_formula_multiply_not_divide():
    force = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [1e-13, 0.0, 0.0]])
    scale = 2.0
    out = fx.radial_compression(force, scale)
    norm = np.linalg.norm(force, axis=-1, keepdims=True)
    expected = (force / np.maximum(norm, 1e-12)) * np.arcsinh(norm / scale)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=0)
    assert out[1].tolist() == [0.0, 0.0, 0.0]  # zero force stays exactly zero
    assert np.isfinite(out).all()
    with pytest.raises(fx.XtbFeatureError):
        fx.radial_compression(force, 0.0)


def test_event_force_signed_hand_value_and_swap_symmetry():
    coords = np.zeros((3, 3))
    coords[0] = [0.0, 0.0, 0.0]
    coords[1] = [1.0, 0.0, 0.0]
    force = np.zeros((3, 3))
    force[0] = [2.0, 0.0, 0.0]
    force[1] = [1.0, 0.0, 0.0]
    val, valid = fx.event_force_signed(force, coords, np.array([0]), np.array([1]), np.array([1.0]))
    assert valid.tolist() == [True]
    assert val[0, 0] == pytest.approx((2.0 - 1.0) / 2.0)
    swapped, valid2 = fx.event_force_signed(force, coords, np.array([1]), np.array([0]),
                                            np.array([1.0]))
    assert valid2.tolist() == [True]
    assert swapped[0, 0] == pytest.approx(val[0, 0])


def test_event_force_degenerate_bond_and_invalid_force_masked():
    coords = np.zeros((2, 3))
    force = np.ones((2, 3))
    val, valid = fx.event_force_signed(force, coords, np.array([0]), np.array([1]), np.array([1.0]))
    assert valid.tolist() == [False] and val[0, 0] == 0.0
    coords[1] = [0.0, 1.0, 0.0]
    val, valid = fx.event_force_signed(force, coords, np.array([0]), np.array([1]), np.array([1.0]),
                                       force_valid=np.array([False, True]))
    assert valid.tolist() == [False]


def test_key_force_hot_uses_compressed_force_for_norm_and_projections():
    force = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    basis = np.zeros((2, 8, 3))
    basis[0, 0] = [1.0, 0.0, 0.0]
    basis[0, 1] = [0.0, 1.0, 0.0]
    hot, mask = fx.key_force_hot(force, np.array([0, 1]), basis, scale=2.0)
    assert hot.shape == (2, 9) and mask.shape == (2, 8)
    compressed = fx.radial_compression(force, 2.0)
    assert hot[0, 0] == pytest.approx(compressed[0, 0])  # compressed norm, not raw 3.0
    assert hot[0, 1] == pytest.approx(compressed[0, 0])
    assert hot[0, 2] == pytest.approx(0.0)
    assert mask[0, 0] and mask[0, 1]
    assert not mask[0, 2]  # degenerate zero basis -> invalid projection
    assert hot[1, 0] == pytest.approx(compressed[1, 1])


def test_key_force_hot_physical_zero_remains_valid():
    basis = np.stack([np.eye(3)[i % 3] for i in range(8)])[None, :, :]  # [1,8,3]
    hot, mask = fx.key_force_hot(np.zeros((1, 3)), np.array([0]), basis, scale=1.0)
    assert hot.shape == (1, 9) and hot[0, 0] == 0.0
    assert mask.tolist() == [[True] * 8]


def test_env_force_rms_hand_value_and_masks():
    force = np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [1.0, 0.0, 0.0]])[None]
    env = np.array([False, True, True])[None]
    val, valid = fx.env_force_rms(force, env)
    assert valid.tolist() == [True]
    assert val[0, 0] == pytest.approx(np.sqrt((16.0 + 1.0) / 2.0))
    val, valid = fx.env_force_rms(force, np.array([[False, False, False]]))
    assert valid.tolist() == [False] and val[0, 0] == 0.0
    val, valid = fx.env_force_rms(force, env, force_valid=np.array([[True, False, True]]))
    assert valid.tolist() == [False]


def test_masked_zero_semantics_and_nan_rejection():
    values = np.array([1.5, -2.0, 0.0], dtype=np.float32)
    mask = np.array([True, False, True])
    out = fx.masked_zero(values, mask)
    assert out[1] == 0.0 and np.signbit(out[1]) is np.False_
    assert out[0] == 1.5 and out[2] == 0.0 and mask[2]  # physical zero keeps mask true
    with pytest.raises(fx.XtbFeatureError):
        fx.assert_no_nan_inf(np.array([0.0, np.nan]), "x")
    with pytest.raises(fx.XtbFeatureError):
        fx.masked_zero(np.array([np.inf, 0.0]), np.array([True, True]))


# ---------------------------------------------------------------------------
# CRG equal-weight normalization
# ---------------------------------------------------------------------------


def test_equal_weight_median_does_not_let_large_group_dominate():
    # group A: 10 entities at 1.0; group B: 1 entity at 100.0 -> groups weigh equally
    values = np.array([1.0] * 10 + [100.0])
    groups = np.array(["A"] * 10 + ["B"])
    fit = fx.fit_equal_weight_scale(values, np.ones(11, bool), groups)
    assert fit["scale"] == pytest.approx(1.0)
    assert fit["n_groups"] == 2 and fit["n_entities"] == 11
    pool_mean = values.mean()
    assert fit["scale"] != pytest.approx(pool_mean)


def test_zero_median_refits_on_nonzero_and_floor_and_degenerate():
    vals = np.array([0.0, 0.0, 0.0, 2.0])
    fit = fx.fit_equal_weight_scale(vals, np.ones(4, bool), np.array(["g"] * 4))
    assert fit["fallback"] == "refit_on_nonzero" and fit["scale"] == pytest.approx(2.0)
    fit = fx.fit_equal_weight_scale(np.zeros(3), np.ones(3, bool), np.array(["g"] * 3))
    assert fit["degenerate"] and fit["status"] == "degenerate_scale" and fit["scale"] == 1.0
    fit = fx.fit_equal_weight_scale(np.array([1e-15, 2e-15]), np.ones(2, bool),
                                    np.array(["g", "g"]))
    assert fit["status"] == "floor_applied" and fit["scale"] == fx.SCALE_FLOOR
    fit = fx.fit_equal_weight_scale(np.array([1.0]), np.zeros(1, bool), np.array(["g"]))
    assert fit["status"] == "no_valid_values" and fit["degenerate"]


def test_dev_family_extremes_do_not_change_inner_train_fit():
    train_vals = np.array([0.5, 1.0, 1.5, 2.0])
    train_groups = np.array(["c1", "c1", "c2", "c2"])
    base = fx.fit_equal_weight_scale(train_vals, np.ones(4, bool), train_groups)
    # eval values are never passed to the fit; appending them must not matter
    mixed_vals = np.concatenate([train_vals, [1e9, -1e9]])
    mixed_valid = np.array([True] * 4 + [False] * 2)
    mixed_groups = np.concatenate([train_groups, ["dev", "family"]])
    same = fx.fit_equal_weight_scale(mixed_vals, mixed_valid, mixed_groups)
    assert same["scale"] == base["scale"]
    assert same["n_entities"] == base["n_entities"] == 4


def test_assign_inner_split_deterministic_disjoint_and_20pct():
    crgs = [f"RXN_{i:010d}" for i in range(500)]
    train, valid = fx.assign_inner_split(crgs, seed=17)
    assert not (train & valid).any() and (train | valid).all()
    assert 0.12 < valid.mean() < 0.28
    train2, valid2 = fx.assign_inner_split(crgs, seed=17)
    assert np.array_equal(valid, valid2)
    _, valid_other = fx.assign_inner_split(crgs, seed=29)
    assert not np.array_equal(valid, valid_other)


# ---------------------------------------------------------------------------
# Zero-leakage guards
# ---------------------------------------------------------------------------


def test_confirm_read_raises_sealed_split_access_first():
    with pytest.raises(SplitViolation) as excinfo:
        fx.refuse_confirm_read("confirm")
    assert excinfo.value.code == "SEALED_SPLIT_ACCESS"
    fx.refuse_confirm_read("confirm", confirm_read=True)  # explicit final-run only
    with pytest.raises(SplitViolation) as excinfo:
        fx.refuse_confirm_read("not_a_split")
    assert excinfo.value.code == "UNKNOWN_SPLIT"


def test_pool_build_scope_rejects_dev_family_and_confirm():
    fx.assert_pool_build_scope(["RXN_1", "RXN_2"], ["RXN_900"])
    with pytest.raises(SplitViolation) as excinfo:
        fx.assert_pool_build_scope(["RXN_1", "RXN_DEV"], ["RXN_DEV", "RXN_FAMILY"])
    assert excinfo.value.code == "EVAL_ASSET_READ"
    with pytest.raises(SplitViolation) as excinfo:
        fx.assert_pool_build_scope(["confirm_0001"], ["confirm_0001"])
    assert excinfo.value.code == "SEALED_SPLIT_ACCESS"


# ---------------------------------------------------------------------------
# Feature store (memmap roundtrip)
# ---------------------------------------------------------------------------


def _toy_store(tmp_path, n=3):
    positions = np.array([10, 20, 30], dtype=np.int64)
    s = n
    arrays = {
        "positions": positions,
        "delta_energy": np.array([0.5, 0.0, -1.5], dtype=np.float32),
        "energy_ev_current": np.array([0.0, 1.0, 2.0], dtype=np.float32),
        "force_offsets": np.array([0, 3, 6, 9], dtype=np.int64),
        "force_ev_per_angstrom": np.arange(9, dtype=np.float32).reshape(3, 3),
        "key_offsets": np.zeros(s + 1, dtype=np.int64),
        "event_offsets": np.zeros(s + 1, dtype=np.int64),
        "x0_global_frame_id": np.array([1, -1, 3], dtype=np.int64),
        "x0_frame_key": np.array([b"a" * 64, b"b" * 64, b"c" * 64], dtype="S64"),
        "x0_energy_ev": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "x0_binding_rule": np.array([0, 1, 0], dtype=np.uint8),
        "intent_direction": np.array([0, 1, 0], dtype=np.uint8),
        "mask_E": np.array([True, False, True]),
        "mask_Fp": np.zeros(s, bool),
        "mask_Fk": np.zeros(s, bool),
        "mask_Fe": np.zeros(s, bool),
    }
    coverage = pa.table({
        "position": pa.array(positions),
        "x0_global_frame_id": pa.array(arrays["x0_global_frame_id"]),
        "x0_binding_rule": pa.array(arrays["x0_binding_rule"]),
        "intent_direction": pa.array(arrays["intent_direction"]),
        "has_E": pa.array([True, False, True]),
        "missing_reason": pa.array(["", "x0_scf_not_converged", ""]),
    })
    normalization = {17: {"schema": "v61_xtb_normalization_v1", "seed": 17,
                          "channels": {"E": {"scale": 1.25, "status": "ok"}}}}
    manifest = {"groups": ["E", "Fp", "Fk", "Fe"], "matrix_id": "eg11",
                "units": {"force": "eV/Angstrom", "energy": "eV"},
                "guards": {"confirm_read": False}}
    return arrays, coverage, normalization, manifest


def test_write_and_load_feature_store(tmp_path):
    arrays, coverage, normalization, manifest = _toy_store(tmp_path)
    root = fx.write_feature_store(tmp_path / "cache", "toy_build", arrays, coverage,
                                  normalization, manifest)
    assert (root / "feature_manifest.json").exists()
    assert (root / "coverage.parquet").exists()
    for name in ("positions", "delta_energy", "force_ev_per_angstrom"):
        assert (root / f"{name}.npy").exists()
    doc = json.loads((root / "feature_manifest.json").read_text(encoding="utf-8"))
    assert doc["schema"] == fx.SCHEMA and doc["n_positions"] == 3
    assert doc["matrix_id"] == "eg11" and "arrays" in doc
    store = fx.load_feature_store(root)
    assert np.asarray(store["positions"]).tolist() == [10, 20, 30]
    assert np.asarray(store["x0_global_frame_id"]).tolist() == [1, -1, 3]
    assert store.normalization(17)["channels"]["E"]["scale"] == 1.25
    assert store.coverage().num_rows == 3
    assert store.rows_for([10, 30]).tolist() == [0, 2]


def test_store_rejects_unsorted_gathers_and_missing_positions(tmp_path):
    arrays, coverage, normalization, manifest = _toy_store(tmp_path)
    root = fx.write_feature_store(tmp_path / "cache", "toy_build", arrays, coverage,
                                  normalization, manifest)
    store = fx.load_feature_store(root)
    with pytest.raises(fx.XtbFeatureError):
        store.rows_for([20, 10])
    with pytest.raises(fx.XtbFeatureError):
        store.rows_for([10, 999])


def test_store_validation_rejects_bad_offsets_nan_and_masked_nonzero(tmp_path):
    arrays, coverage, normalization, manifest = _toy_store(tmp_path)
    bad = dict(arrays)
    bad["force_offsets"] = np.array([0, 3, 2, 9], dtype=np.int64)
    with pytest.raises(fx.XtbFeatureError) as excinfo:
        fx.write_feature_store(tmp_path / "cache", "bad_offsets", bad, coverage, normalization, manifest)
    assert excinfo.value.code == "OFFSETS"
    bad = dict(arrays)
    bad["delta_energy"] = np.array([0.5, np.nan, -1.5], dtype=np.float32)
    with pytest.raises(fx.XtbFeatureError) as excinfo:
        fx.write_feature_store(tmp_path / "cache", "bad_nan", bad, coverage, normalization, manifest)
    assert excinfo.value.code == "NONFINITE"
    bad = dict(arrays)
    bad["delta_energy"] = np.array([0.5, 9.0, -1.5], dtype=np.float32)  # masked row non-zero
    with pytest.raises(fx.XtbFeatureError) as excinfo:
        fx.write_feature_store(tmp_path / "cache", "bad_mask", bad, coverage, normalization, manifest)
    assert excinfo.value.code == "MASK_ZERO"
    assert not (tmp_path / "cache" / "bad_mask").exists()  # atomic: nothing published


def test_write_refuses_existing_build_without_overwrite(tmp_path):
    arrays, coverage, normalization, manifest = _toy_store(tmp_path)
    fx.write_feature_store(tmp_path / "cache", "toy_build", arrays, coverage, normalization, manifest)
    with pytest.raises(fx.XtbFeatureError) as excinfo:
        fx.write_feature_store(tmp_path / "cache", "toy_build", arrays, coverage,
                               normalization, manifest)
    assert excinfo.value.code == "BUILD_EXISTS"


def test_validate_positions_ascending_required(tmp_path):
    arrays, coverage, normalization, manifest = _toy_store(tmp_path)
    bad = dict(arrays)
    bad["positions"] = np.array([30, 20, 10], dtype=np.int64)
    with pytest.raises(fx.XtbFeatureError) as excinfo:
        fx.write_feature_store(tmp_path / "cache", "bad_pos", bad, coverage, normalization, manifest)
    assert excinfo.value.code == "ARRAY_SCHEMA"
