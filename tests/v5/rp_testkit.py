"""Tiny fixtures for the V7.0 RP-RL engine tests (tests/v5 only; no kernel imports).

Minimal H-transfer ``H0-C1 ... H2`` with ``O3`` spectator; RP core = {0,1,2}
(union of the edit edges), spectator inactive.  The V6 forward-view key set
equals the RP core here (no extra CV atoms).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pes2ts_core.contracts.rp_actions import RPBudget, RPPhysicalStateV1  # noqa: E402
from pes2ts_core.contracts.rp_records import canonical_sha256  # noqa: E402
from pes2ts_core.generation.planning.rp_fake_backend import FakeRelaxBackend  # noqa: E402
from pes2ts_v5.configs.rl import RPBudgetSpec, RPRolloutConfig, RPRunConfig  # noqa: E402
from pes2ts_v5.data.forward_view_build import IntentRecord  # noqa: E402
from pes2ts_v5.data.rp_rollout import FakeTeacher  # noqa: E402
from pes2ts_v5.models.rp_rl import DummyReferenceMove, RPActorCritic  # noqa: E402

Z: tuple[int, ...] = (1, 6, 1, 8)
ACTIVE: tuple[bool, ...] = (True, True, True, False)
XYZ: np.ndarray = np.array([[1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.30, 0.25, 0.0], [0.0, 1.40, 0.10]])
TARGET: np.ndarray = np.array([[0.35, 0.05, 0.0], [0.0, 0.0, 0.0], [-1.10, 0.10, 0.0], [0.05, 1.45, 0.05]])
COMPONENT_MASK: np.ndarray = np.repeat(np.asarray(ACTIVE)[:, None], 3, axis=1)


def intent() -> IntentRecord:
    return IntentRecord(curve_id="c0", direction="fwd", atoms=Z, orders={(0, 1): (1.0, 0.0), (0, 2): (0.0, 1.0)},
                        delta_b={(0, 1): -1.0, (0, 2): 1.0}, cv_coordinates=((0, 1), (0, 2)))


def graph_ref() -> str:
    return canonical_sha256({"edits": [["break", [0, 1]], ["form", [0, 2]]], "atomic_numbers": list(Z)})


def make_state(*, step_id: int = 0, xyz: np.ndarray | None = None, energy: float | None = None,
               policy_version: str = "test-v0") -> RPPhysicalStateV1:
    gradient = None if energy is None else np.zeros((4, 3))
    return RPPhysicalStateV1(
        reaction_id="RXN_T1", episode_id="RXN_T1:ep0", step_id=step_id, atomic_numbers=Z,
        xyz=XYZ.copy() if xyz is None else np.asarray(xyz, dtype=np.float64), charge=0, multiplicity=1,
        reaction_graph_ref=graph_ref(), active_mask=ACTIVE, energy_absolute=energy,
        energy_relative=None if energy is None else 0.0, gradient=gradient,
        budget_remaining=RPBudget(steps=8 - step_id, gradient_calls=4096, cpu_seconds=400.0, wall_seconds=800.0),
        physics_quality="UNOBSERVED" if energy is None else "CONVERGED",
        physics_version="unobserved" if energy is None else "fake_harmonic_v1", policy_version=policy_version)


def make_config(*, max_steps: int = 4, batch: int = 1, iterations: int = 3, seed: int = 17,
                run_id: str = "rp_test", **ppo) -> RPRunConfig:
    from pes2ts_v5.configs.rl import RPPPOConfig, RPResourceConfig

    return RPRunConfig(run_id=run_id, seed=seed, backend_kind="fake",
                       rollout=RPRolloutConfig(budget=RPBudgetSpec(max_steps, 64, 16.0, 32.0),
                                               episodes_per_batch=batch, orca_workers=1, max_steps=max_steps,
                                               seed=seed),
                       ppo=RPPPOConfig(**ppo), resource=RPResourceConfig(iterations=iterations),
                       reference=__import__("pes2ts_v5.configs.rl", fromlist=["RPReferenceConfig"])
                       .RPReferenceConfig(move_checkpoint="dummy", kind="dummy", seed=seed))


def make_model(cfg: RPRunConfig) -> RPActorCritic:
    torch.manual_seed(cfg.seed)
    return RPActorCritic.build(reference_move=DummyReferenceMove(seed=3), process_reference=None,
                               actor_config=cfg.actor, critic_config=cfg.critic)


def make_backend(*, script=(), seconds_per_atom: float = 0.0) -> FakeRelaxBackend:
    return FakeRelaxBackend(target_xyz=TARGET, script=script, seconds_per_atom=seconds_per_atom)


def make_teacher() -> FakeTeacher:
    return FakeTeacher(TARGET)
