"""Parity gate: RP cohort inner split == ``v53mp_pool_split`` (frozen rule).

Lives in ``tests/v5`` because ``tests/data`` must not import the engine zone.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from pes2ts_data.splits.rp_cohort import inner_split, load_pilot_cohort, sha256_ids
from pes2ts_v5.data.curve_strata import v53mp_pool_split

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cohort():
    return load_pilot_cohort(repo_root=ROOT)


@pytest.mark.parametrize("seed", [17, 0, 1, 12345])
def test_numpy_mirror_equals_v53mp_pool_split(cohort, seed) -> None:
    via_v5 = inner_split(cohort, seed, v53mp_pool_split)
    via_np = inner_split(cohort, seed)
    assert via_v5.interaction_train == via_np.interaction_train
    assert via_v5.checkpoint_select == via_np.checkpoint_select


def test_seed17_digests_match_manifest(cohort) -> None:
    split = inner_split(cohort, 17, v53mp_pool_split)
    assert len(split.interaction_train) == 4000
    assert sha256_ids(split.interaction_train) == (
        "907d51e3d2abc073520d15f13e5752a44a4868bea097062d5d8670e4326c5fa0")
    assert sha256_ids(split.checkpoint_select) == (
        "f70d6d29bf53a0be542869e13c4404f5c4c78ccd259c50206322a15ded213aef")
