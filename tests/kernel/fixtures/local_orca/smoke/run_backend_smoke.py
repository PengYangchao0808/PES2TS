"""Real-backend smoke: relax_step(state, action, backend=LocalOrcaRelaxBackend(), config).

Run on Windows (ORCA inside WSL):
    python tests/kernel/fixtures/local_orca/smoke/run_backend_smoke.py [keep_dir]
Prints the transition record payload (status, energies, timings, frame check).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from pes2ts_core.contracts.rp_actions import RPBudget, RPPhysicalStateV1  # noqa: E402
from pes2ts_core.contracts.rp_records import canonical_sha256  # noqa: E402
from pes2ts_core.contracts.rp_relax import RPPhysicsConfigV1  # noqa: E402
from pes2ts_core.generation.planning.rp_environment import relax_step  # noqa: E402
from pes2ts_core.generation.planning.rp_shield import decide_action  # noqa: E402
from pes2ts_core.integration.local_orca import LocalOrcaRelaxBackend  # noqa: E402

Z = (1, 1, 6, 8)  # keep atom order: H H C O (active = the two H, positions 0 and 1)
XYZ = np.array([
    [0.000000, 0.940000, -0.600000],
    [0.000000, -0.940000, -0.600000],
    [0.000000, 0.000000, 0.000000],
    [0.000000, 0.000000, 1.220000],
])
MASK = (True, True, False, False)


def main() -> None:
    keep = sys.argv[1] if len(sys.argv) > 1 else None
    state = RPPhysicalStateV1(
        reaction_id="RXN_SMOKE_H2CO", episode_id="RXN_SMOKE_H2CO:ep0", step_id=0,
        atomic_numbers=Z, xyz=XYZ, charge=0, multiplicity=1,
        reaction_graph_ref=canonical_sha256({"edits": [["break", [0, 2]], ["form", [0, 3]]]}),
        active_mask=MASK, budget_remaining=RPBudget(steps=48, gradient_calls=100, cpu_seconds=60.0,
                                                    wall_seconds=120.0))
    rng = np.random.default_rng(0)
    sampled = rng.normal(0.0, 0.01, size=(4, 3)).astype(np.float32)
    sampled[~np.asarray(MASK)] = 0.0
    action = decide_action(state, state.action_space(), sampled, mean=0.0, std=0.01)
    print("shield:", action.shield_code, action.shield_intervened)
    backend = LocalOrcaRelaxBackend(evidence_dir=keep, keep_fraction=1.0)
    print("launcher:", backend.launcher.name, "available:", backend.available())
    config = RPPhysicsConfigV1()
    t0 = time.monotonic()
    record = relax_step(state, action, backend=backend, config=config)
    payload = record.to_payload()
    print(json.dumps({k: payload[k] for k in (
        "step_status", "orca_status", "energy_absolute", "n_attempts", "n_energy_eval",
        "n_gradient_eval", "n_orca_iterations", "cpu_seconds", "wall_seconds", "terminated",
        "truncated", "termination_reason", "cost_missing_reason")}, indent=1))
    print("delta_xyz_effective (max |.| per atom):", None if record.delta_xyz_effective is None
          else np.round(np.abs(record.delta_xyz_effective).max(axis=1), 6).tolist())
    print("gradient_raw shape:", None if record.gradient_raw is None else record.gradient_raw.shape)
    print("relax_step wall:", round(time.monotonic() - t0, 3), "s")


if __name__ == "__main__":
    main()
