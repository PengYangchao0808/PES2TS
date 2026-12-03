"""V7.0 RP-RL cohort loader (pointer manifest, digests, roles, inner split).

Pure-stdlib + numpy; no datastore access.  ``tests/data`` never imports
``pes2ts_v5`` (engine zone), so the equality test against
``v53mp_pool_split`` lives in ``tests/v5/test_rp_cohort_split_parity.py``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pes2ts_data.splits.rp_cohort import (
    COHORT_ROLES,
    PILOT_MANIFEST,
    ROLE_CHECKPOINT_SELECT,
    ROLE_INTERACTION_TRAIN,
    RPCohortError,
    inner_split,
    load_pilot_cohort,
    numpy_inner_split,
    sha256_ids,
    write_run_manifest_entries,
)

ROOT = Path(__file__).resolve().parents[2]
SEED17 = {"interaction_train": (4000, "907d51e3d2abc073520d15f13e5752a44a4868bea097062d5d8670e4326c5fa0"),
          "checkpoint_select": (1000, "f70d6d29bf53a0be542869e13c4404f5c4c78ccd259c50206322a15ded213aef")}


@pytest.fixture(scope="module")
def cohort():
    return load_pilot_cohort(PILOT_MANIFEST, repo_root=ROOT)


def test_default_path_is_frozen_pointer() -> None:
    assert PILOT_MANIFEST.as_posix() == "data/manifests/v7_rl_pilot_5k_v1.json"
    assert (ROOT / PILOT_MANIFEST).is_file()


def test_5000_unique_ids_and_parent_sha(cohort) -> None:
    assert cohort.size == 5000
    assert len(set(cohort.ids)) == 5000
    assert cohort.parent_sha256.startswith("c0d2cb2a") and len(cohort.parent_sha256) == 64
    assert cohort.ids_sha256.startswith("8e6b85f4")
    assert cohort.canonical_reaction_groups == 5000


def test_inherits_parent_prefix_without_resampling(cohort) -> None:
    parent = json.loads(cohort.parent_path.read_text(encoding="utf-8"))
    ids50 = parent["subsets"]["pool"]["50k"]
    assert list(cohort.ids) == parent["subsets"]["pool"]["5k"]
    assert ids50[:5000] == list(cohort.ids)  # strict prefix, order preserved


def test_zero_leak_dev_confirm(cohort) -> None:
    assert len(cohort.dev_ids) == 589 and len(cohort.confirm_ids) == 2000
    assert not (set(cohort.ids) & cohort.dev_ids)
    assert not (set(cohort.ids) & cohort.confirm_ids)


def test_tampered_manifest_rejected(tmp_path, cohort) -> None:
    doc = json.loads((ROOT / PILOT_MANIFEST).read_text(encoding="utf-8"))
    doc["parent"]["sha256"] = "0" * 64
    bad = tmp_path / "data" / "manifests" / "bad.json"
    bad.parent.mkdir(parents=True)
    bad.write_text(json.dumps(doc), encoding="utf-8")
    shutil.copy(ROOT / doc["parent"]["path"], tmp_path / doc["parent"]["path"])
    with pytest.raises(RPCohortError) as exc:
        load_pilot_cohort(bad, repo_root=tmp_path)
    assert exc.value.code == "PARENT_SHA_MISMATCH"


def test_inner_split_seed17_matches_frozen_digests(cohort) -> None:
    split = inner_split(cohort, 17)
    for role, (count, digest) in SEED17.items():
        ids = split.roles[role]
        assert len(ids) == count and sha256_ids(ids) == digest
    assert not (set(split.interaction_train) & set(split.checkpoint_select))
    assert len(split.interaction_train) + len(split.checkpoint_select) == 5000
    assert set(split.interaction_train) | set(split.checkpoint_select) == set(cohort.ids)


def test_injected_splitter_is_honoured(cohort) -> None:
    seen = {}

    def splitter(records, *, pool_curve_ids, seed, inner_val_fraction):
        seen.update(n=len(records), pool=len(pool_curve_ids), seed=seed, frac=inner_val_fraction)
        val = list(records)[:1000]
        train = list(records)[1000:]
        return [cohort.ids.index(r.curve_id) for r in train], [cohort.ids.index(r.curve_id) for r in val]

    split = inner_split(cohort, 5, splitter)
    assert seen == {"n": 5000, "pool": 5000, "seed": 5, "frac": 0.2}
    assert split.interaction_train == tuple(sorted(cohort.ids[1000:]))
    assert split.checkpoint_select == tuple(sorted(cohort.ids[:1000]))


def test_numpy_mirror_is_deterministic_and_curve_isolated(cohort) -> None:
    a = numpy_inner_split(cohort.ids, seed=17)
    b = numpy_inner_split(cohort.ids, seed=17)
    assert a == b
    assert len(a[1]) == 1000 and not (set(a[0]) & set(a[1]))
    assert numpy_inner_split(cohort.ids, seed=18) != a


def test_manifest_entries_exact_lists_and_digests(cohort, tmp_path) -> None:
    split = inner_split(cohort, 17)
    out = tmp_path / "entries.json"
    doc = write_run_manifest_entries(cohort, split, out_path=out)
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk == doc
    assert doc["schema_version"] == "pes2ts_rp_run_manifest_entries_v1"
    assert doc["cohort"]["parent_sha256"] == cohort.parent_sha256
    assert doc["cohort"]["ids_sha256"] == cohort.ids_sha256
    assert doc["cohort"]["canonical_reaction_groups"] == 5000
    assert tuple(doc["entries"][ROLE_INTERACTION_TRAIN]["ids"]) == split.interaction_train
    assert doc["entries"][ROLE_CHECKPOINT_SELECT]["sha256"] == SEED17["checkpoint_select"][1]
    assert doc["entries"][ROLE_INTERACTION_TRAIN]["retain_failed_and_censored"] is True
    assert doc["entries"][ROLE_INTERACTION_TRAIN]["backfill"] is None
    assert set(doc["entries"]) == set(COHORT_ROLES)


def test_confirm_role_is_sealed_refusal(cohort) -> None:
    split = inner_split(cohort, 17)
    for role in ("confirm", "test", "holdout"):
        with pytest.raises(RPCohortError) as exc:
            write_run_manifest_entries(cohort, split, roles=(role,))
        assert exc.value.code == "SEALED_CONFIRM"
    with pytest.raises(RPCohortError) as exc:
        write_run_manifest_entries(cohort, split, roles=("bogus",))
    assert exc.value.code == "ROLE_UNKNOWN"
