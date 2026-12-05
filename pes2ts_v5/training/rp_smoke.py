"""Fake-backend smoke pieces of the RP-RL dispatch (engineering runs only).

Split out of ``rp_dispatch`` to keep both under the 350-line file cap: the
cohort-geometry fake backend, the per-atom-count fake teacher, the tiny smoke
inputs and the ``runner smoke`` command body.
"""

from __future__ import annotations

import numpy as np

from pes2ts_core.contracts.rp_actions import RPPhysicalStateV1
from pes2ts_core.contracts.rp_records import RPTeacherRecordV1, canonical_sha256
from pes2ts_core.generation.planning.rp_fake_backend import FakeRelaxBackend
from pes2ts_v5.data.forward_view_build import IntentRecord
from pes2ts_v5.data.rp_rollout import FakeTeacher


class FakeInputsBackend(FakeRelaxBackend):
    """Fake backend for real cohort geometries: the proposed frame is the well centre."""

    kind = "fake"

    def __init__(self, **kw) -> None:
        super().__init__(target_xyz=np.zeros((1, 3)), **kw)

    def submit(self, request):  # type: ignore[override]
        self.target_xyz = np.asarray(request["source"]["xyz"], dtype=np.float64)  # type: ignore[index]
        return super().submit(request)


class CohortFakeTeacher:
    """Fake teacher for engineering runs on mixed-size cohorts: one harmonic
    well per atom count (``FakeTeacher`` is bound to a single geometry)."""

    def __init__(self) -> None:
        self._teachers: dict[int, FakeTeacher] = {}

    def __call__(self, transitions, state: RPPhysicalStateV1) -> RPTeacherRecordV1 | None:
        key = len(state.atomic_numbers)
        if key not in self._teachers:
            self._teachers[key] = FakeTeacher(state.xyz)
        return self._teachers[key](transitions, state)


_SMOKE_XYZ = np.array([[1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.30, 0.25, 0.0], [0.0, 1.40, 0.10]])
_SMOKE_Z = (1, 6, 1, 8)
_SMOKE_MASK = (True, True, True, False)


def _smoke_inputs(n: int = 4):
    """Tiny synthetic H-transfer states + intents (engineering smoke only, fake backend)."""
    from pes2ts_core.contracts.rp_actions import RPBudget

    states = [RPPhysicalStateV1(
        reaction_id=f"RXN_SMOKE_{i:04d}", episode_id=f"RXN_SMOKE_{i:04d}:ep0", step_id=0,
        atomic_numbers=_SMOKE_Z, xyz=_SMOKE_XYZ.copy(), charge=0, multiplicity=1,
        reaction_graph_ref=canonical_sha256({"edits": [[0, 1], [0, 2]], "i": i}),
        active_mask=_SMOKE_MASK, budget_remaining=RPBudget(48, 1200, 3600.0, 7200.0)) for i in range(n)]
    intent = IntentRecord(curve_id="smoke", direction="forward", atoms=_SMOKE_Z,
                          orders={(0, 1): (1.0, 0.0), (0, 2): (0.0, 1.0)},
                          delta_b={(0, 1): -1.0, (0, 2): 1.0}, cv_coordinates=((0, 2),))
    return states, {s.reaction_id: intent for s in states}


__all__ = ["CohortFakeTeacher", "FakeInputsBackend", "_smoke_inputs"]
