"""Sharded slot format tests (writer/reader roundtrip, integrity, resume)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pes2ts_v5.data.dual_decoder_slots import SlotShardWriter, read_slots
from pes2ts_v5.data.slot_shard_format import (
    CONTRACT_ARRAY_NAMES,
    DIGEST_RECIPE,
    SHARD_SCHEMA,
    SlotShardError,
    contract_digest,
)


def _contract(position: int, *, direction: str = "forward") -> dict:
    rng = np.random.default_rng(position)
    n_keys, n_events = 3, 2
    contract = {
        "key_node_rows": np.array([0, 1, 2], dtype=np.int64),
        "key_atomic_numbers": np.array([6, 7, 8], dtype=np.int64),
        "key_positions": rng.normal(size=(n_keys, 3)).astype(np.float32),
        "event_pair_key_slots": np.array([[0, 1], [1, 2]], dtype=np.int64),
        "event_pair_node_rows": np.array([[0, 1], [1, 2]], dtype=np.int64),
        "event_sign": np.array([1.0, -1.0], dtype=np.float32),
        "event_delta_b": np.array([0.5, -0.5], dtype=np.float32),
        "event_offsets": rng.normal(size=(n_events, 3)).astype(np.float32),
        "key_basis": rng.normal(size=(n_keys, 7, 3)).astype(np.float32),
        "key_basis_mask": np.ones((n_keys, 7), dtype=bool),
        "key_graph_index": np.zeros(n_keys, dtype=np.int64),
        "slot_n_keys": np.asarray(n_keys, dtype=np.int64),
        "slot_n_events": np.asarray(n_events, dtype=np.int64),
        "position": int(position),
        "direction": direction,
    }
    contract["slot_digest"] = contract_digest(
        {name: contract[name] for name in CONTRACT_ARRAY_NAMES})
    return contract


def _write_store(tmp_path, positions=(5, 9, 12, 20, 21), shard_size=3):
    writer = SlotShardWriter(tmp_path, shard_size=shard_size,
                             store_build_id="test_build",
                             source_sha256={"stage1_manifest_sha256": "abc"})
    for position in positions:
        writer.add(_contract(position))
    return writer.close()


def test_roundtrip_positions_and_contract(tmp_path):
    manifest = _write_store(tmp_path)
    assert manifest["schema"] == SHARD_SCHEMA
    assert manifest["n_positions"] == 5
    assert manifest["shard_count"] == 2
    assert manifest["complete"] is True
    assert manifest["digest_recipe"] == DIGEST_RECIPE
    assert manifest["slot_contract"]["store_build_id"] == "test_build"
    assert manifest["stage1_manifest_sha256"] == "abc"
    assert "Fp" in manifest["slot_contract"]["hot_layout"]
    store = read_slots(tmp_path)
    assert type(store).__name__ == "SlotShardStore"
    assert store.positions.tolist() == [5, 9, 12, 20, 21]
    contract = store.get(12)
    assert int(contract["slot_n_keys"]) == 3
    assert int(contract["slot_n_events"]) == 2
    assert contract["direction"] == "forward"
    for name in CONTRACT_ARRAY_NAMES:
        assert name in contract
    assert len(contract["slot_digest"]) == 64
    assert sum(1 for _ in store.iter_contracts()) == 5


def test_digest_recipe_is_reproducible(tmp_path):
    contract = _contract(7)
    arrays = {name: contract[name] for name in CONTRACT_ARRAY_NAMES}
    assert contract["slot_digest"] == contract_digest(arrays)
    _write_store(tmp_path, positions=(7,))
    store = read_slots(tmp_path)
    # verify=True recomputes the 13-array digest for the returned slot.
    assert store.get(7)["slot_digest"] == contract["slot_digest"]


def test_digest_rejection(tmp_path):
    bad = _contract(5)
    bad["slot_digest"] = "0" * 64
    writer = SlotShardWriter(tmp_path, shard_size=2)
    writer.add(bad)
    writer.close()
    store = read_slots(tmp_path)
    with pytest.raises(SlotShardError, match="SLOT_SHARD_DIGEST"):
        store.get(5)


def test_shard_sha_rejection(tmp_path):
    _write_store(tmp_path, positions=(5, 9))
    shard = sorted(tmp_path.glob("shard_*.npz"))[0]
    payload = bytearray(shard.read_bytes())
    payload[-1] = (payload[-1] + 1) % 256
    shard.write_bytes(bytes(payload))
    store = read_slots(tmp_path)
    with pytest.raises(SlotShardError, match="SLOT_SHARD_CORRUPT"):
        store.get(5)


def test_crash_resume_skips_completed_shards(tmp_path):
    writer = SlotShardWriter(tmp_path, shard_size=2)
    for position in (5, 9):
        writer.add(_contract(position))
    writer._flush()  # simulate a crash after the first completed shard
    del writer
    manifest = json.loads((tmp_path / "slots_manifest.json").read_text("utf-8"))
    assert manifest["shard_count"] == 1
    assert manifest["complete"] is False
    resumed = SlotShardWriter(tmp_path, shard_size=2)
    for position in (12, 20):
        resumed.add(_contract(position))
    manifest = resumed.close()
    assert manifest["shard_count"] == 2
    assert manifest["complete"] is True
    store = read_slots(tmp_path)
    assert store.positions.tolist() == [5, 9, 12, 20]


def test_manifest_sha_rejection(tmp_path):
    _write_store(tmp_path, positions=(5,))
    path = tmp_path / "slots_manifest.json"
    doc = json.loads(path.read_text("utf-8"))
    doc["n_positions"] = 999
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SlotShardError, match="SLOT_SHARD_MANIFEST"):
        read_slots(tmp_path)


def test_duplicate_or_descending_position_refused(tmp_path):
    writer = SlotShardWriter(tmp_path, shard_size=2)
    writer.add(_contract(9))
    with pytest.raises(SlotShardError, match="SLOT_SHARD_ORDER"):
        writer.add(_contract(9))
    with pytest.raises(SlotShardError, match="SLOT_SHARD_ORDER"):
        writer.add(_contract(5))
    writer.close()
