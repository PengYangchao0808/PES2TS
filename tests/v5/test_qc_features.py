"""Unit tests for the stage-2 eg11 QC adapter (synthetic store)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pes2ts_v5.data.qc_features import QCFeatureStore, QCLoadError


def _write_store(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    positions = np.array([10, 20], dtype=np.int64)
    np.save(root / "positions.npy", positions)
    np.save(root / "key_offsets.npy",
            np.array([0, 2, 4], dtype=np.int64))
    np.save(root / "event_offsets.npy",
            np.array([0, 1, 3], dtype=np.int64))
    np.save(root / "delta_energy.npy",
            np.array([0.5, -0.25], dtype=np.float32))
    np.save(root / "mask_E.npy", np.array([True, False]))
    np.save(root / "force_valid.npy", np.array([True, True]))
    np.save(root / "force_key_s17.npy",
            np.arange(4 * 9, dtype=np.float32).reshape(4, 9))
    np.save(root / "mask_Fk_s17.npy", np.array([True, True]))
    np.save(root / "force_event_s17.npy",
            np.array([[1.0], [2.0], [3.0]], dtype=np.float32))
    np.save(root / "mask_Fp_s17.npy", np.array([True, True]))
    np.save(root / "force_env_s17.npy",
            np.array([[0.75], [0.1]], dtype=np.float32))
    np.save(root / "mask_Fe_s17.npy", np.array([True, True]))
    (root / "normalization_17.json").write_text(
        json.dumps({"channels": {}}), encoding="utf-8")
    (root / "feature_manifest.json").write_text(
        json.dumps({"n_positions": 2}), encoding="utf-8")


def test_qc_full_groups(tmp_path: Path) -> None:
    _write_store(tmp_path)
    store = QCFeatureStore(tmp_path, seed=17)
    key_index = np.array([0, 1], dtype=np.int64)
    pair_index = np.array([[0], [1]], dtype=np.int64)
    qc = store.build_qc(10, key_index=key_index,
                        pair_index=pair_index,
                        qc_groups=("E", "Fp", "Fk", "Fe"))
    assert qc["move_qc"].shape == (2, 12)
    assert qc["move_mask"].shape == (2, 12)
    # E / Fe broadcast per key
    assert np.allclose(qc["move_qc"][:, 0], 0.5)
    assert qc["move_mask"][:, 0].all()
    assert np.allclose(qc["move_qc"][:, 11], 0.75)
    # Fk block + ch0 placeholder exact zero / mask false
    assert np.allclose(qc["move_qc"][:, 2:11], np.arange(18).reshape(2, 9))
    assert not qc["move_mask"][:, 10].any()
    # Fp mask-aware mean to incident keys: single (0,1) event -> both 1.0
    assert np.allclose(qc["move_qc"][:, 1], [1.0, 1.0])
    assert qc["move_mask"][:, 1].all()
    # P3 views
    assert np.allclose(qc["process_graph_qc"], 0.5)
    assert qc["process_pair_mask"].all()
    assert np.allclose(qc["process_pair_qc"].ravel(), [1.0])


def test_qc_disabled_groups_are_exact_zero(tmp_path: Path) -> None:
    _write_store(tmp_path)
    store = QCFeatureStore(tmp_path, seed=17)
    qc = store.build_qc(10, key_index=np.array([0, 1]),
                        pair_index=np.array([[0, 0], [1, 1]]),
                        qc_groups=())
    assert not qc["move_qc"].any()
    assert not qc["move_mask"].any()
    assert not qc["process_graph_qc"].any()
    assert not qc["process_pair_qc"].any()


def test_qc_group_aliases_and_missing_position(tmp_path: Path) -> None:
    _write_store(tmp_path)
    store = QCFeatureStore(tmp_path, seed=17)
    qc = store.build_qc(10, key_index=np.array([0, 1]),
                        pair_index=np.array([[0], [1]]),
                        qc_groups=("fp",))
    assert qc["process_pair_mask"].all()
    with pytest.raises(QCLoadError):
        store.build_qc(999, key_index=np.array([0]), pair_index=np.zeros(
            (2, 0), dtype=np.int64), qc_groups=("E",))
