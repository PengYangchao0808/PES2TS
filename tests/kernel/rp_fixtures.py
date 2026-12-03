"""Shared synthetic fixtures for the V7.0 RP-RL tests (no data, no ORCA).

The minimal reaction is a 4-atom H-transfer with one spectator:
``H0 - C1 ... H2`` with edits ``break(0,1)`` and ``form(0,2)`` and ``O3`` as a
spectator.  Active core (union of edit atoms) = positions ``{0, 1, 2}``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pes2ts_core.contracts.rp_actions import RPBudget, RPPhysicalStateV1
from pes2ts_core.contracts.rp_records import canonical_sha256

MINIMAL_ATOMIC_NUMBERS: tuple[int, ...] = (1, 6, 1, 8)
MINIMAL_EDITS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("break", (0, 1)),
    ("form", (0, 2)),
)
MINIMAL_ACTIVE_MASK: tuple[bool, ...] = (True, True, True, False)
MINIMAL_XYZ: np.ndarray = np.array(
    [
        [1.07, 0.0, 0.0],   # H0 (transferring)
        [0.0, 0.0, 0.0],    # C1
        [-1.30, 0.25, 0.0],  # H2 (acceptor)
        [0.0, 1.40, 0.10],  # O3 spectator
    ]
)
#: Target geometry of the fake reduced PES (H0 moved halfway toward H2).
MINIMAL_TARGET_XYZ: np.ndarray = np.array(
    [
        [0.35, 0.05, 0.0],
        [0.0, 0.0, 0.0],
        [-1.10, 0.10, 0.0],
        [0.05, 1.45, 0.05],
    ]
)


def reaction_graph_ref() -> str:
    return canonical_sha256(
        {"edits": [[kind, list(pair)] for kind, pair in MINIMAL_EDITS],
         "atomic_numbers": list(MINIMAL_ATOMIC_NUMBERS)}
    )


def make_state(*, step_id: int = 0, xyz: np.ndarray | None = None,
               energy: float | None = None, physics_quality: str = "UNOBSERVED",
               policy_version: str = "test-policy-v0") -> RPPhysicalStateV1:
    gradient = None
    if energy is not None:
        from pes2ts_core.generation.planning.rp_fake_backend import harmonic_energy_gradient

        gradient = harmonic_energy_gradient(MINIMAL_XYZ, MINIMAL_TARGET_XYZ)[1]
    return RPPhysicalStateV1(
        reaction_id="RXN_TEST_0001",
        episode_id="RXN_TEST_0001:ep0",
        step_id=step_id,
        atomic_numbers=MINIMAL_ATOMIC_NUMBERS,
        xyz=MINIMAL_XYZ.copy() if xyz is None else np.asarray(xyz, dtype=np.float64),
        charge=0,
        multiplicity=1,
        reaction_graph_ref=reaction_graph_ref(),
        active_mask=MINIMAL_ACTIVE_MASK,
        energy_absolute=energy,
        energy_relative=0.0 if energy is not None else None,
        gradient=gradient,
        budget_remaining=RPBudget(steps=48 - step_id, gradient_calls=100, cpu_seconds=60.0,
                                  wall_seconds=120.0),
        physics_quality=physics_quality,
        physics_version="unobserved" if energy is None else "fake_harmonic_v1",
        policy_version=policy_version,
    )


def make_fake_irc_curve(n_frames: int = 6) -> dict[str, Any]:
    """Straight-line synthetic IRC from ``MINIMAL_XYZ`` to ``MINIMAL_TARGET_XYZ``."""
    frames = []
    for i in range(n_frames):
        t = i / (n_frames - 1)
        frames.append((MINIMAL_XYZ + t * (MINIMAL_TARGET_XYZ - MINIMAL_XYZ)).tolist())
    return {
        "schema_version": "pes2ts_rp_irc_curve_bundle_v1",
        "reference_irc_id": "IRC_TEST_0001",
        "atomic_numbers": list(MINIMAL_ATOMIC_NUMBERS),
        "frames": frames,
        "source_split": "train",
    }


__all__ = [
    "MINIMAL_ACTIVE_MASK",
    "MINIMAL_ATOMIC_NUMBERS",
    "MINIMAL_EDITS",
    "MINIMAL_TARGET_XYZ",
    "MINIMAL_XYZ",
    "make_fake_irc_curve",
    "make_state",
    "reaction_graph_ref",
]
