"""RP-RL Contract v1 -- physical state, action and action space (V7.0).

Pure numpy data contracts for the Relaxed-PES reinforcement-learning episode
defined by ``docs/contracts/PES2TS_RP_RL_Contract_v1.md`` (§2–§3).  They are
the frozen interface layer between the chemistry/physics kernel (Shield,
environment, local ORCA backend) and the torch engine (Actor/Critic); this
module therefore imports numpy only (no torch, no data zone, no truth).

Key invariants (enforced by ``validate()`` / typed ``RPActionError``):

* ``active_mask`` is a fixed 0-based *position* mask; it never changes inside
  an episode and non-active atoms carry exactly zero action mean/std/sample.
* Gaussian actions are evaluated on the **raw sampled** action.  An action
  that leaves the legal box (|component| > ``max_component_a``), is
  non-finite, or has non-zero non-core components is a typed rejection — it
  is never clamped and never executed (``action_executed is None``).
* ``old_log_prob`` is computed once on the sampled action and is immutable
  afterwards; environment retries (SCF halving) are separate attempts with
  their own action records and costs.

Units: coordinates Å, energies Hartree, gradients Hartree/Bohr, charges e.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Mapping

import numpy as np

from pes2ts_core.utils.hashing import JSONValue, sha256_bytes, stable_json_dumps

STATE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_physical_state_v1"
ACTION_SCHEMA_VERSION: Final[str] = "pes2ts_rp_action_v1"
ACTION_SPACE_SCHEMA_VERSION: Final[str] = "pes2ts_rp_action_space_v1"

#: Per-atom Cartesian component cap (Å).  |a_i,c| <= 0.20 for every active
#: atom ``i`` and component ``c`` (MoveProcessContract cap, contract §3.2).
MAX_COMPONENT_A: Final[float] = 0.20
#: Fixed per-component Gaussian standard deviation in Å (first round).
ACTION_STD_A: Final[float] = 0.01
#: Raw-frame constraint tolerance (Å): active atoms must not move.
EPSILON_CONSTRAINT_A: Final[float] = 1e-4
#: Maximum logical steps per episode (contract §5.2 ``BUDGET_STOP``).
MAX_STEPS: Final[int] = 48

#: Fields that must never reach an Actor tensor (contract §1 / §4).
FORBIDDEN_ACTOR_FIELDS: Final[tuple[str, ...]] = (
    "reference_ts",
    "reference_arc_length",
    "causal_progress",
    "causal_progress_signed",
    "global_aligned_progress",
    "target_displacement",
    "target_active_action",
    "d_t_star",
    "future_frames",
    "final_score",
    "optts_result",
    "irc_result",
    "split",
    "family",
)

STEP_STATUSES: Final[tuple[str, ...]] = (
    "CONVERGED",
    "MAXITER_SOFT",
    "ACTION_ILLEGAL",
    "CONSTRAINT_FAIL",
    "SCF_FAIL",
    "GEOMETRY_FAIL",
    "TIMEOUT",
    "PARSER_FAIL",
)

TERMINATION_REASONS: Final[tuple[str, ...]] = (
    "CANDIDATE_SUBMIT",
    "BUDGET_STOP",
    "STAGNATION_STOP",
    "PHYSICAL_ABORT",
    "FALLBACK_STOP",
    "EXTERNAL_TRUNCATION",
)

SHIELD_OK: Final[str] = "OK"
SHIELD_REJECT_OVER_CAP: Final[str] = "REJECT_OVER_CAP"
SHIELD_REJECT_NONFINITE: Final[str] = "REJECT_NONFINITE"
SHIELD_REJECT_OFF_CORE: Final[str] = "REJECT_OFF_CORE"
SHIELD_REJECT_COLLISION: Final[str] = "REJECT_COLLISION"
SHIELD_REJECT_MASK_MISMATCH: Final[str] = "REJECT_MASK_MISMATCH"


class RPActionError(ValueError):
    """Typed rejection for RP action/state contract violations."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise RPActionError(code, detail)


def _sha(payload: JSONValue) -> str:
    return sha256_bytes(stable_json_dumps(payload).encode("utf-8"))


def _check_mask(active_mask: np.ndarray, n_atoms: int, label: str) -> None:
    _require(active_mask.shape == (n_atoms,), "MASK_SHAPE", f"{label} must be [N]={n_atoms}")
    _require(bool(active_mask.any()), "MASK_EMPTY", f"{label} has no active atom")
    _require(bool(np.all(np.isfinite(active_mask.astype(float)))), "MASK_NONFINITE", label)


def _check_xyz(xyz: np.ndarray, n_atoms: int, label: str) -> None:
    _require(xyz.shape == (n_atoms, 3), "XYZ_SHAPE", f"{label} must be [N,3], got {xyz.shape}")
    _require(bool(np.all(np.isfinite(xyz))), "XYZ_NONFINITE", f"{label} has non-finite values")


def _f32_list(arr: np.ndarray) -> list:
    """Serialize a float array with float32 precision (archive precision)."""
    return np.asarray(arr, dtype=np.float32).astype(float).tolist()


def _bool_list(mask: np.ndarray) -> list[bool]:
    return [bool(v) for v in np.asarray(mask, dtype=bool).ravel()]


# ---------------------------------------------------------------------------
# Action space (frozen per episode)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RPActionSpace:
    """Frozen legal action box of one episode (contract §2.1, §3.2).

    ``atomic_numbers`` and ``active_mask`` fix the identity of the action
    space; ``action_space_sha256`` binds every sampled action to it.
    """

    atomic_numbers: tuple[int, ...]
    active_mask: tuple[bool, ...]
    max_component_a: float = MAX_COMPONENT_A

    def __post_init__(self) -> None:
        n = len(self.atomic_numbers)
        _require(n >= 2, "ATOMS_INVALID", "need at least two atoms")
        _require(all(z > 0 for z in self.atomic_numbers), "ATOMS_INVALID", "Z must be positive")
        _require(len(self.active_mask) == n, "MASK_SHAPE", f"active_mask must be [N]={n}")
        _check_mask(np.asarray(self.active_mask, dtype=bool), n, "active_mask")
        _require(self.max_component_a > 0.0, "CAP_INVALID", "max_component_a must be positive")

    @property
    def n_atoms(self) -> int:
        return len(self.atomic_numbers)

    @property
    def n_active(self) -> int:
        return int(sum(self.active_mask))

    @property
    def mask(self) -> np.ndarray:
        return np.asarray(self.active_mask, dtype=bool)

    @property
    def component_mask(self) -> np.ndarray:
        """``[N,3]`` boolean mask of the Gaussian probability dimensions."""
        return np.repeat(self.mask[:, None], 3, axis=1)

    @property
    def action_space_sha256(self) -> str:
        return _sha(self.to_payload())

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "schema_version": ACTION_SPACE_SCHEMA_VERSION,
            "atomic_numbers": list(self.atomic_numbers),
            "active_mask": list(self.active_mask),
            "max_component_a": float(self.max_component_a),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, JSONValue]) -> "RPActionSpace":
        _require(
            payload.get("schema_version") == ACTION_SPACE_SCHEMA_VERSION,
            "SCHEMA_UNKNOWN",
            f"expected {ACTION_SPACE_SCHEMA_VERSION}",
        )
        return cls(
            atomic_numbers=tuple(int(z) for z in payload["atomic_numbers"]),  # type: ignore[index]
            active_mask=tuple(bool(v) for v in payload["active_mask"]),  # type: ignore[index]
            max_component_a=float(payload["max_component_a"]),  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Physical state (contract §3.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RPBudget:
    steps: int
    gradient_calls: int
    cpu_seconds: float
    wall_seconds: float

    def __post_init__(self) -> None:
        for name in ("steps", "gradient_calls"):
            _require(getattr(self, name) > 0, "BUDGET_INVALID", f"{name} must be positive")
        for name in ("cpu_seconds", "wall_seconds"):
            _require(getattr(self, name) > 0.0, "BUDGET_INVALID", f"{name} must be positive")

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "steps": self.steps,
            "gradient_calls": self.gradient_calls,
            "cpu_seconds": float(self.cpu_seconds),
            "wall_seconds": float(self.wall_seconds),
        }


@dataclass(frozen=True, slots=True)
class RPPhysicalStateV1:
    """Observable + physical state of one step (contract §3.1).

    Nullable quantities (``None``) are *missing observations*, never zeros:
    consumers must read the accompanying ``*_mask`` flags.
    """

    reaction_id: str
    episode_id: str
    step_id: int
    atomic_numbers: tuple[int, ...]
    xyz: np.ndarray                       # (N,3) float64 Å
    charge: int
    multiplicity: int
    reaction_graph_ref: str               # sha256 of the frozen reaction graph
    active_mask: tuple[bool, ...]
    energy_absolute: float | None = None  # Hartree, bound to physics_version
    energy_relative: float | None = None  # Hartree, relative to episode start
    gradient: np.ndarray | None = None    # (N,3) Hartree/Bohr, unprojected
    partial_charge: np.ndarray | None = None   # (N,) e
    partial_charge_mask: np.ndarray | None = None   # (N,) bool
    wiberg_ref: str | None = None         # sha256 ref of sparse-edge WBO table
    process_pred: Mapping[str, JSONValue] | None = None
    previous_delta_eff: np.ndarray | None = None   # (N,3) Å
    budget_remaining: RPBudget | None = None
    physics_quality: str = "UNOBSERVED"   # CONVERGED / MAXITER_SOFT / UNOBSERVED
    physics_version: str = "unobserved"
    policy_version: str = "uninitialized"

    def __post_init__(self) -> None:
        n = len(self.atomic_numbers)
        _require(n >= 2, "ATOMS_INVALID", "need at least two atoms")
        _require(all(z > 0 for z in self.atomic_numbers), "ATOMS_INVALID", "Z must be positive")
        _require(self.step_id >= 0, "STEP_INVALID", "step_id must be >= 0")
        _require(len(self.active_mask) == n, "MASK_SHAPE", f"active_mask must be [N]={n}")
        _check_mask(self.mask, n, "active_mask")
        _check_xyz(self.xyz, n, "xyz")
        for name in ("reaction_id", "episode_id", "reaction_graph_ref"):
            _require(bool(getattr(self, name)), "IDENTITY_MISSING", f"{name} is empty")
        for name in ("energy_absolute", "energy_relative"):
            value = getattr(self, name)
            _require(value is None or np.isfinite(value), "ENERGY_NONFINITE", name)
        if self.gradient is not None:
            _require(self.gradient.shape == (n, 3), "GRADIENT_SHAPE", "gradient must be [N,3]")
            _require(bool(np.all(np.isfinite(self.gradient))), "GRADIENT_NONFINITE", "gradient")
        if self.partial_charge is not None:
            _require(self.partial_charge.shape == (n,), "CHARGE_SHAPE", "partial_charge must be [N]")
            _require(self.partial_charge_mask is not None, "CHARGE_MASK_MISSING", "mask required")
        if self.previous_delta_eff is not None:
            _check_xyz(self.previous_delta_eff, n, "previous_delta_eff")
        _require(self.physics_quality in STEP_STATUSES + ("UNOBSERVED",), "QUALITY_UNKNOWN",
                 f"physics_quality {self.physics_quality!r} unknown")

    @property
    def mask(self) -> np.ndarray:
        return np.asarray(self.active_mask, dtype=bool)

    @property
    def n_atoms(self) -> int:
        return len(self.atomic_numbers)

    def action_space(self, *, max_component_a: float = MAX_COMPONENT_A) -> RPActionSpace:
        return RPActionSpace(self.atomic_numbers, self.active_mask, max_component_a)

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "reaction_id": self.reaction_id,
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "atomic_numbers": list(self.atomic_numbers),
            "xyz": _f32_list(self.xyz),
            "charge": self.charge,
            "multiplicity": self.multiplicity,
            "reaction_graph_ref": self.reaction_graph_ref,
            "active_mask": list(self.active_mask),
            "energy_absolute": self.energy_absolute,
            "energy_relative": self.energy_relative,
            "gradient": None if self.gradient is None else _f32_list(self.gradient),
            "partial_charge": None if self.partial_charge is None else _f32_list(self.partial_charge),
            "partial_charge_mask": None if self.partial_charge_mask is None
            else _bool_list(self.partial_charge_mask),
            "wiberg_ref": self.wiberg_ref,
            "process_pred": None if self.process_pred is None else dict(self.process_pred),
            "previous_delta_eff": None if self.previous_delta_eff is None
            else _f32_list(self.previous_delta_eff),
            "budget_remaining": None if self.budget_remaining is None
            else self.budget_remaining.to_payload(),
            "physics_quality": self.physics_quality,
            "physics_version": self.physics_version,
            "policy_version": self.policy_version,
        }

    def state_sha256(self) -> str:
        return _sha(self.to_payload())


# ---------------------------------------------------------------------------
# Action (contract §3.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RPActionV1:
    """One Gaussian MOVE action with its Shield verdict.

    ``action_sampled`` is the raw sample (non-core components must be zero);
    ``action_executed`` equals it when legal and is ``None`` on rejection.
    """

    action_sampled: np.ndarray          # (N,3) float32
    action_mean_old: np.ndarray         # (N,3) float32
    action_std_old: np.ndarray          # (N,3) float32 (per component)
    old_log_prob: float | None
    action_executed: np.ndarray | None
    shield_intervened: bool
    shield_code: str
    active_mask: tuple[bool, ...]
    action_space_sha256: str
    schema_version: str = ACTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        n = len(self.active_mask)
        for name in ("action_sampled", "action_mean_old", "action_std_old"):
            arr = getattr(self, name)
            _require(arr.shape == (n, 3), "ACTION_SHAPE", f"{name} must be [N,3], got {arr.shape}")
        if self.old_log_prob is None:
            # A non-finite sample has no density: only that rejection may
            # carry ``None``.  Every other step keeps its raw probability.
            _require(self.shield_intervened and self.shield_code == SHIELD_REJECT_NONFINITE,
                     "LOGPROB_MISSING", "old_log_prob=None is only valid for REJECT_NONFINITE")
        else:
            _require(np.isfinite(self.old_log_prob), "LOGPROB_NONFINITE", "old_log_prob")
        _require(bool(self.shield_code), "SHIELD_CODE_MISSING", "shield_code is empty")
        if self.shield_intervened:
            _require(self.action_executed is None, "EXECUTED_ON_REJECT",
                     "a rejected action must not be executed")
        else:
            _require(self.action_executed is not None, "EXECUTED_MISSING",
                     "a legal action must carry action_executed")
            _require(self.action_executed.shape == (n, 3), "ACTION_SHAPE",
                     "action_executed must be [N,3]")
            _require(np.array_equal(self.action_executed, self.action_sampled),
                     "EXECUTED_NOT_SAMPLED", "legal executed action must equal the raw sample")

    @property
    def mask(self) -> np.ndarray:
        return np.asarray(self.active_mask, dtype=bool)

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "schema_version": self.schema_version,
            "action_sampled": _f32_list(self.action_sampled),
            "action_mean_old": _f32_list(self.action_mean_old),
            "action_std_old": _f32_list(self.action_std_old),
            "old_log_prob": None if self.old_log_prob is None else float(self.old_log_prob),
            "action_executed": None if self.action_executed is None
            else _f32_list(self.action_executed),
            "shield_intervened": bool(self.shield_intervened),
            "shield_code": self.shield_code,
            "active_mask": list(self.active_mask),
            "action_space_sha256": self.action_space_sha256,
        }


def gaussian_log_prob(action: np.ndarray, mean: np.ndarray, std: np.ndarray,
                      component_mask: np.ndarray) -> float:
    """Independent per-component Gaussian log-prob summed over masked dims.

    Non-masked components contribute exactly zero (they are not summed), so
    the value depends only on the active Cartesian components.
    """
    a = np.asarray(action, dtype=np.float64)
    m = np.asarray(mean, dtype=np.float64)
    cmask = np.asarray(component_mask, dtype=bool)
    s = np.broadcast_to(np.asarray(std, dtype=np.float64), a.shape) if np.ndim(std) == 0 \
        else np.asarray(std, dtype=np.float64)
    if not (a.shape == m.shape == s.shape == cmask.shape):
        raise RPActionError("SHAPE_MISMATCH", "action/mean/std/mask shapes differ")
    if not bool(np.all(np.isfinite(a[cmask]))) or not bool(np.all(np.isfinite(m[cmask]))):
        raise RPActionError("LOGPROB_NONFINITE", "action or mean has non-finite masked values")
    if not bool(np.all(s[cmask] > 0.0)) or not bool(np.all(np.isfinite(s[cmask]))):
        raise RPActionError("STD_INVALID", "std must be finite and positive on masked dims")
    z = (a[cmask] - m[cmask]) / s[cmask]
    k = int(cmask.sum())
    return float(-0.5 * float(np.dot(z, z)) - k * (0.5 * np.log(2.0 * np.pi)) - float(np.sum(np.log(s[cmask]))))


@dataclass(frozen=True, slots=True)
class ShieldDecision:
    """Result of the legality check (rp_shield.py implements the chemistry)."""

    legal: bool
    shield_code: str
    action_executed: np.ndarray | None
    detail: str = field(default="")


__all__ = [
    "ACTION_SCHEMA_VERSION",
    "ACTION_SPACE_SCHEMA_VERSION",
    "ACTION_STD_A",
    "EPSILON_CONSTRAINT_A",
    "FORBIDDEN_ACTOR_FIELDS",
    "MAX_COMPONENT_A",
    "MAX_STEPS",
    "SHIELD_OK",
    "SHIELD_REJECT_COLLISION",
    "SHIELD_REJECT_MASK_MISMATCH",
    "SHIELD_REJECT_NONFINITE",
    "SHIELD_REJECT_OFF_CORE",
    "SHIELD_REJECT_OVER_CAP",
    "STEP_STATUSES",
    "STATE_SCHEMA_VERSION",
    "TERMINATION_REASONS",
    "RPActionError",
    "RPActionSpace",
    "RPActionV1",
    "RPBudget",
    "RPPhysicalStateV1",
    "ShieldDecision",
    "gaussian_log_prob",
]
