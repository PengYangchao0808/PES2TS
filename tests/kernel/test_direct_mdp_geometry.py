"""Unit fixtures for the dormant direct-MDP geometry helpers reused by the RP Shield.

Only ``bonded_mask`` / ``has_catastrophic_overlap`` are exercised here (the RP
loop reuses exactly these two); reward coefficients and terminal logic of
``direct_mdp`` are deliberately not imported anywhere in V7.0.
"""

from __future__ import annotations

import numpy as np

from pes2ts_core.generation.planning.direct_mdp import (
    BOND_SCALE,
    OVERLAP_FACTOR,
    bonded_mask,
    has_catastrophic_overlap,
)

WATER = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97], [0.0, 0.93, -0.24]])
WATER_Z = np.array([8, 1, 1])


def test_bonded_mask_water_topology_and_symmetry() -> None:
    bonded = bonded_mask(WATER, WATER_Z)
    assert bonded.dtype == bool and bonded.shape == (3, 3)
    assert bonded[0, 1] and bonded[0, 2] and not bonded[1, 2]
    assert not bonded.diagonal().any()
    assert np.array_equal(bonded, bonded.T)


def test_bonded_mask_respects_scale_cutoff() -> None:
    far = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    assert not bonded_mask(far, np.array([8, 1])).any()
    r_sum = 0.66 + 0.31  # O + H: 1.15 * r_sum < r_sum + 0.17 < 1.2 * r_sum
    stretched = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r_sum + 0.17]])
    assert bonded_mask(stretched, np.array([8, 1]), scale=1.2)[0, 1]
    assert not bonded_mask(stretched, np.array([8, 1]), scale=BOND_SCALE)[0, 1]


def test_catastrophic_overlap_threshold_is_scaled_radius_sum() -> None:
    r_sum = 0.66 + 0.31  # O + H
    near = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, OVERLAP_FACTOR * r_sum - 0.01]])
    at = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, OVERLAP_FACTOR * r_sum + 0.01]])
    assert has_catastrophic_overlap(near, np.array([8, 1]))
    assert not has_catastrophic_overlap(at, np.array([8, 1]))
    assert not has_catastrophic_overlap(WATER, WATER_Z)
    assert has_catastrophic_overlap(WATER, WATER_Z, factor=1.0)
    assert not has_catastrophic_overlap(WATER[:1], WATER_Z[:1])  # single atom never overlaps itself


def test_unknown_element_falls_back_to_default_radius() -> None:
    z = np.array([54, 1])  # Xe not in the radii table -> 1.20 Å default
    close = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.6]])
    assert has_catastrophic_overlap(close, z)
