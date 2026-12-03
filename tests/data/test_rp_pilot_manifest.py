"""Wave 0 gate for data/manifests/v7_rl_pilot_5k_v1.json (pointer manifest).

Pure-stdlib test (json + hashlib): no datastore access, <1 s.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "manifests" / "v7_rl_pilot_5k_v1.json"
EXPECTED_PARENT_SHA = "c0d2cb2aabde403277d413a113f57924877cc370784865e65951678690b7d7f3"
EXPECTED_IDS_SHA = "8e6b85f41d372791c645e9bd6f3feaa1261bbc0e06ac4f0bd568240e18e18bbc"


def _sha_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def parent(manifest: dict) -> tuple[dict, bytes]:
    raw = (ROOT / manifest["parent"]["path"]).read_bytes()
    return json.loads(raw.decode("utf-8")), raw


def test_schema_and_role(manifest: dict) -> None:
    assert manifest["schema"] == "pes2ts_v7_rl_pilot_5k_v1"
    assert manifest["status"] == "frozen_pointer"
    assert "NOT a test set" in manifest["role"]
    assert len(manifest["repo_head"]) == 40


def test_parent_sha256_matches_disk(manifest: dict, parent: tuple[dict, bytes]) -> None:
    _, raw = parent
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_PARENT_SHA
    assert manifest["parent"]["sha256"] == EXPECTED_PARENT_SHA


def test_selector_yields_5000_unique_ids(manifest: dict, parent: tuple[dict, bytes]) -> None:
    pdoc, _ = parent
    sel = manifest["parent"]["selector"]
    assert sel == "$.subsets.pool['5k']"
    ids = pdoc["subsets"]["pool"]["5k"]
    assert len(ids) == 5000
    assert len(set(ids)) == 5000
    assert manifest["counts"]["unique_ids"] == 5000


def test_strict_prefix_of_50k(parent: tuple[dict, bytes]) -> None:
    pdoc, _ = parent
    ids50 = pdoc["subsets"]["pool"]["50k"]
    ids5 = pdoc["subsets"]["pool"]["5k"]
    assert len(ids50) == 50000
    assert ids50[: len(ids5)] == ids5  # order AND membership


def test_zero_dev_confirm_intersection(parent: tuple[dict, bytes]) -> None:
    pdoc, _ = parent
    ids = set(pdoc["subsets"]["pool"]["5k"])
    dev, confirm = pdoc["subsets"]["dev"], pdoc["subsets"]["confirm"]
    assert len(dev) == 589 and len(confirm) == 2000
    assert not (ids & set(dev))
    assert not (ids & set(confirm))


def test_ids_sha256_recomputed(parent: tuple[dict, bytes], manifest: dict) -> None:
    pdoc, _ = parent
    ids = pdoc["subsets"]["pool"]["5k"]
    digest = _sha_ids(ids)
    assert digest == EXPECTED_IDS_SHA
    assert manifest["ids_sha256_join_newline_no_trailing"] == digest


def test_seed17_split_is_disjoint_80_20(manifest: dict) -> None:
    """Only cheap consistency; digests are pinned to seed 17 (reproducible via v53mp_pool_split)."""
    s17 = manifest["inner_split"]["seed17"]
    assert s17["interaction_train"]["count"] == 4000
    assert s17["checkpoint_select"]["count"] == 1000
    assert s17["interaction_train"]["sha256"] != s17["checkpoint_select"]["sha256"]
    assert manifest["inner_split"]["function"] == "pes2ts_v5.data.curve_strata.v53mp_pool_split"
