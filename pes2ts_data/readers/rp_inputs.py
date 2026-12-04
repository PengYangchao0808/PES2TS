"""V7.0 RP-RL frozen run inputs -- LOADER (Windows side; pure numpy, no WSL).

``load_rp_inputs(manifest_dir, roles=...)`` rebuilds the RL runner's start
states (:class:`~pes2ts_core.contracts.rp_actions.RPPhysicalStateV1`, step 0,
unobserved physics, full episode budget) and the per-reaction intent records
from the artifact written by :func:`pes2ts_data.ingest.rp_inputs.build_rp_inputs`.
Both are keyed by ``reaction_id`` (== ``curve_id``), exactly as
``pes2ts_v5.training.rl_runner`` looks them up.

:class:`RPIntentRecord` is field-compatible with
``pes2ts_v5.data.forward_view_build.IntentRecord`` (``build_frame`` only reads
those fields); the data zone never imports ``pes2ts_v5``.

Charge/multiplicity are only what idx_v2 carried.  Curves without them are
*excluded* from the returned states unless the caller passes an explicit
``charge_multiplicity_fallback=(charge, multiplicity)`` -- the loader never
invents a value on its own.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from pes2ts_core.contracts.rp_actions import RPBudget, RPPhysicalStateV1
from pes2ts_core.utils.hashing import sha256_bytes, sha256_file, stable_json_dumps

__all__ = ["SCHEMA", "SEALED_ROLES", "BUDGET", "RPIntentRecord", "RPInputsError", "edits_sha256", "load_rp_inputs"]

SCHEMA: Final[str] = "pes2ts_rp_inputs_v1"
SEALED_ROLES: Final[tuple[str, ...]] = ("confirm", "test", "holdout")
#: Episode budget of the first RP-RL round (contract §5.2).
BUDGET: Final[RPBudget] = RPBudget(steps=48, gradient_calls=1200, cpu_seconds=3600.0, wall_seconds=7200.0)
_RAGGED: Final[tuple[str, ...]] = ("z", "xyz", "active", "edits", "orders", "cv")


class RPInputsError(ValueError):
    """Typed loader refusal (stable ``.code``)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class RPIntentRecord:
    """Field-compatible with ``pes2ts_v5.data.forward_view_build.IntentRecord``."""

    curve_id: str
    direction: str
    atoms: tuple[int, ...]
    orders: dict[tuple[int, int], tuple[float, float]]
    delta_b: dict[tuple[int, int], float]
    cv_coordinates: tuple[tuple[int, int], ...]
    cv_target_deltas: tuple[float, ...] = ()


def edits_sha256(edits: Sequence[Sequence[float]]) -> str:
    """``reaction_graph_ref``: sha256 over the stable JSON of ``[[i,j,d,b_src,b_tgt],...]``."""
    payload = [[int(e[0]), int(e[1]), float(e[2]), float(e[3]), float(e[4])] for e in edits]
    return sha256_bytes(stable_json_dumps(payload).encode("utf-8"))


def _slices(data: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    return {k: data[f"_{k}_offsets"] for k in _RAGGED}


def load_rp_inputs(manifest_dir: str | Path, *, roles: tuple[str, ...] = (),
                   charge_multiplicity_fallback: tuple[int, int] | None = None
                   ) -> tuple[list[RPPhysicalStateV1], dict[str, RPIntentRecord]]:
    """Return ``(states0, intents)``; ``intents[state.reaction_id]`` holds the state's intent.

    ``roles`` filters the cohort roles recorded by the builder (``()`` = all).
    """
    root = Path(manifest_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise RPInputsError("SCHEMA_UNKNOWN", str(manifest.get("schema")))
    if any(r in SEALED_ROLES for r in roles):
        raise RPInputsError("SEALED_CONFIRM", f"roles {roles} include a sealed role")
    if sha256_file(root / "inputs.npz") != manifest["inputs_sha256"]:
        raise RPInputsError("INPUTS_SHA_MISMATCH", "inputs.npz does not match manifest.json")
    with np.load(root / "inputs.npz", allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    off = _slices(data)  # type: ignore[arg-type]
    states: list[RPPhysicalStateV1] = []
    intents: dict[str, RPIntentRecord] = {}
    for i, cid in enumerate(data["curve_id"].tolist()):
        if roles and data["role"][i] not in roles:
            continue
        charge, mult = int(data["charge"][i]), int(data["multiplicity"][i])
        if not (data["has_charge"][i] and data["has_multiplicity"][i]):
            if charge_multiplicity_fallback is None:
                continue                                   # unknown -> never invented
            charge, mult = (int(v) for v in charge_multiplicity_fallback)
        sl = {k: slice(int(off[k][i]), int(off[k][i + 1])) for k in _RAGGED}
        atoms = tuple(int(v) for v in data["_z"][sl["z"]].reshape(-1))
        edits = [((int(e[0]), int(e[1])), float(e[2]), float(e[3]), float(e[4]))
                 for e in data["_edits"][sl["edits"]]]
        ref = edits_sha256([list(e[0]) + list(e[1:]) for e in edits])
        if ref != str(data["edits_sha256"][i]) or len(atoms) < 2:
            raise RPInputsError("EDITS_SHA_MISMATCH", f"{cid}: edits do not reproduce {ref[:12]}")
        active = set(data["_active"][sl["active"]].reshape(-1).tolist())
        cv = data["_cv"][sl["cv"]]
        intents[cid] = RPIntentRecord(
            curve_id=cid, direction=str(data["direction"][i]), atoms=atoms,
            orders={(int(o[0]), int(o[1])): (float(o[2]), float(o[3])) for o in data["_orders"][sl["orders"]]},
            delta_b={pair: d for pair, d, _, _ in edits},
            cv_coordinates=tuple((int(c[0]), int(c[1])) for c in cv),
            cv_target_deltas=tuple(float(c[2]) for c in cv))
        states.append(RPPhysicalStateV1(
            reaction_id=cid, episode_id=f"{cid}|rp_inputs_v1|{ref[:12]}", step_id=0, atomic_numbers=atoms,
            xyz=np.array(data["_xyz"][sl["xyz"]], dtype=np.float64), charge=charge, multiplicity=mult,
            reaction_graph_ref=ref, active_mask=tuple(a in active for a in range(len(atoms))),
            budget_remaining=BUDGET, physics_quality="UNOBSERVED", physics_version="unobserved",
            policy_version="uninitialized"))
    return states, intents
