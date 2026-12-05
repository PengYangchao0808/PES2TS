"""V7.0 RP-RL experiment configuration (strict dataclasses; unknown fields rejected).

Every config is a frozen ``slots`` dataclass.  ``from_payload`` refuses unknown
keys with a typed :class:`RPConfigError`, ``to_payload`` is JSON-safe and
``config_hash`` is the canonical sha256 of the payload.  The rollout invariants
are enforced here: ``gamma`` exactly 1.0, ``B >= 1``, ``W >= 1``, a fixed mask, a budget.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Final, Mapping, get_type_hints

from pes2ts_core.contracts.core import TypedContractError
from pes2ts_core.contracts.rp_actions import ACTION_STD_A, MAX_COMPONENT_A, MAX_STEPS
from pes2ts_core.contracts.rp_relax import RPPhysicsConfigV1
from pes2ts_core.evaluation.causal_alignment import CausalAlignmentConfig
from pes2ts_core.evaluation.curve_metrics import RPTeacherConfig
from pes2ts_core.utils.hashing import JSONValue, sha256_bytes, stable_json_dumps

CONFIG_SCHEMA_VERSION: Final[str] = "pes2ts_rp_rl_config_v1"
BACKEND_KINDS: Final[tuple[str, ...]] = ("fake", "local_orca")
QC_SCHEMAS: Final[tuple[str, ...]] = ("eg11", "eg11_es")
CANDIDATE_RULES: Final[tuple[str, ...]] = ("highest_energy", "best_process", "low_gradient_near_peak")
TEACHER_SUBSET_FILE: Final[str] = "config/registry/rp_teacher_train_subset_v1.json"   # Day-2 training lock
TEACHER_SUBSET_SHA256: Final[str] = "70581bf99a92a21f9ea6edf013a4d2be862adc4647b33a70cfdb2c77564cb17a"

class RPConfigError(TypedContractError, ValueError):
    """Typed rejection of an invalid RP-RL configuration document."""

def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise RPConfigError(code, detail)

def _is_config(cls: type) -> bool:
    return isinstance(cls, type) and is_dataclass(cls) and hasattr(cls, "from_payload")

def _payload_of(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    if _is_config(type(value)):
        return value.to_payload()
    return value

def _from_payload(cls: type, payload: Mapping[str, JSONValue]) -> Any:
    if not isinstance(payload, Mapping):
        raise RPConfigError("CONFIG_TYPE", f"{cls.__name__} payload must be a mapping")
    unknown = sorted(set(payload) - {f.name for f in fields(cls)})
    if unknown:
        raise RPConfigError("CONFIG_UNKNOWN_FIELD", f"{cls.__name__}: {unknown}")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in payload:
            continue
        raw = payload[f.name]
        kwargs[f.name] = hints[f.name].from_payload(raw) \
            if _is_config(hints[f.name]) and isinstance(raw, Mapping) else raw
    return cls(**kwargs)

def _config_hash(obj: Any) -> str:
    return sha256_bytes(stable_json_dumps(obj.to_payload()).encode("utf-8"))

class _Config:
    """Shared strict payload round-trip (``from_payload`` rejects unknown keys)."""

    def to_payload(self) -> dict[str, JSONValue]:
        return {f.name: _payload_of(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_payload(cls, payload: Mapping[str, JSONValue]) -> "_Config":
        return _from_payload(cls, payload)

# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class RPPhysicsConfig(_Config):
    """Physics/execution parameters mirrored into the frozen ``RPPhysicsConfigV1``."""

    method: str = "GFN2-xTB"
    orca_version: str = "6.1.1"
    maxiter: int = 25
    opt_level: str = "LooseOpt"
    threads: int = 1
    wall_timeout_s: float = 120.0
    constraint_epsilon_a: float = 1e-4
    max_attempts: int = 2
    keep_output: str = "failure_only"
    physics_version: str = "local_orca_6_1_1_gfn2xtb_v1"
    backend: str = "fake"  # YAML plumbing only; validated on RPRunConfig.backend_kind

    def __post_init__(self) -> None:
        try:
            RPPhysicsConfigV1(**{f.name: getattr(self, f.name) for f in fields(self)
                                 if f.name != "backend"})
        except Exception as exc:  # RPActionError -> typed config error
            raise RPConfigError("PHYSICS_CONFIG_INVALID", str(exc)) from exc

    def to_core(self) -> RPPhysicsConfigV1:
        return RPPhysicsConfigV1(**{f.name: getattr(self, f.name) for f in fields(self)
                                    if f.name != "backend"})

@dataclass(frozen=True, slots=True)
class RPActorConfig(_Config):
    """Residual actor: invariant MLP width and the declared residual cap ``u_max``."""

    u_max: float
    hidden_dim: int = 64
    action_std: float = ACTION_STD_A
    seed: int = 17

    def __post_init__(self) -> None:
        _require(0.0 < self.u_max <= MAX_COMPONENT_A, "ACTOR_U_MAX",
                 f"u_max must be in (0, {MAX_COMPONENT_A}], got {self.u_max}")
        _require(self.action_std == ACTION_STD_A, "ACTOR_STD_FIXED",
                 f"action_std must equal ACTION_STD_A={ACTION_STD_A} (first round)")
        _require(self.hidden_dim >= 8, "ACTOR_HIDDEN", "hidden_dim must be >= 8")

@dataclass(frozen=True, slots=True)
class RPCriticConfig(_Config):
    """Privileged critic MLP."""

    hidden_dim: int = 128
    n_layers: int = 2

    def __post_init__(self) -> None:
        _require(self.hidden_dim >= 8 and 1 <= self.n_layers <= 4, "CRITIC_SHAPE",
                 "hidden_dim >= 8 and 1 <= n_layers <= 4")

@dataclass(frozen=True, slots=True)
class RPPPOConfig(_Config):
    """PPO hyper-parameters; ``gamma`` is pinned to 1.0 by the contract."""

    gamma: float = 1.0
    lam: float = 0.95
    clip: float = 0.15
    epochs: int = 4
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    coef_value: float = 0.5
    coef_kl: float = 0.0
    coef_flow: float = 0.1
    coef_entropy: float = 0.0
    max_kl: float = 0.02
    max_joint_kl: float = float("inf")   # second KL guard: a step whose pre-update approx_kl exceeds it is skipped
    coef_bc: float = 0.0                 # BC anchor penalty (MSE vs the initial actor mean, flow-normalised)
    clip_value: bool = True
    bootstrap_truncated: bool = True
    normalise_advantage: bool = True
    minibatch_size: int = 8
    flow_d0: float = 0.08

    def __post_init__(self) -> None:
        _require(self.gamma == 1.0, "PPO_GAMMA", f"gamma must be 1.0, got {self.gamma}")
        _require(0.0 < self.lam <= 1.0 and 0.0 < self.clip < 1.0 and self.max_kl > 0.0 and self.flow_d0 > 0.0
                 and self.max_joint_kl > 0.0, "PPO_SCALE",
                 "need 0 < lam <= 1, 0 < clip < 1, max_kl / max_joint_kl / flow_d0 > 0")
        _require(self.epochs >= 1 and self.minibatch_size >= 1, "PPO_EPOCHS",
                 "epochs >= 1 and minibatch_size >= 1")
        for name in ("actor_lr", "critic_lr", "coef_value", "coef_kl", "coef_flow", "coef_entropy", "coef_bc"):
            _require(getattr(self, name) >= 0.0, "PPO_NEGATIVE", f"{name} must be >= 0")
        _require(self.critic_lr > 0.0, "PPO_LR", "critic_lr must be > 0 (actor_lr == 0 = frozen-actor warm-up)")


@dataclass(frozen=True, slots=True)
class RPRewardConfig(_Config):
    """Anti-hacking reward schema v2 (Day-2, 2026-12-05); ``spec_sha256`` binds every record.

    Mirrors the core ``RPTeacherConfig`` through ``to_teacher_config`` plus the
    rollout-side breakers (see ``pes2ts_core.evaluation.curve_metrics`` for the
    formula; scales are frozen in ``config/registry/rp_reward_scales_v1.json``).
    """

    spec: str = "rp_reward_spec_v2"
    progress_weight: float = 10.0          # w_p   signed local-window progress
    perp_weight: float = 0.10              # w_perp
    path_weight: float = 0.05              # w_d
    path_cap: float = 4.0
    step_cost: float = 0.02                # c_step
    maxiter_soft_penalty: float = 0.10     # r_phys on a MAXITER_SOFT step
    physical_abort_penalty: float = 10.0   # terminal (subtracted on PHYSICAL_ABORT; Day-2 max tightening)
    success_bonus: float = 0.0             # no verified-TS criterion in V7.0
    direction_weight: float = 0.0          # independent cosine reward removed (monitor only)
    max_consecutive_soft: int = 2          # light second-level breaker -> PHYSICAL_ABORT
    max_total_soft: int = 5
    stagnation_threshold: float = 0.005
    stagnation_patience: int = 3
    candidate_rule: str = "highest_energy"
    c_ref: float = 6.0                     # gradient calls per step (P50)
    l_max: float = 0.08                    # Å (owner ruling)
    l_ref: float = 0.1535408972020069      # Å, P50 active-atom effective step length
    d_ref: float = 0.47718275492367995     # Å, P50 aligned path distance
    h_s: float = 0.02                      # teacher look-ahead
    window: float = 0.05                   # causal anchor search window
    jump: float = 0.02                     # max anchor advance per step
    backtrack: float = 0.02                # max signed anchor retreat per step
    kappa: float = 0.5
    d0: float = 0.08
    u_max: float | None = None  # YAML mirror; canonical home is RPActorConfig.u_max

    def __post_init__(self) -> None:
        _require(self.candidate_rule in CANDIDATE_RULES, "REWARD_RULE",
                 f"candidate_rule must be one of {CANDIDATE_RULES}")
        _require(self.stagnation_patience >= 1 and self.stagnation_threshold >= 0.0,
                 "REWARD_STAGNATION", "stagnation_patience >= 1 and threshold >= 0")
        _require(self.d0 > 0.0 and 0.0 < self.jump <= self.window + 1e-12, "REWARD_SCALE",
                 "d0 > 0 and 0 < jump <= window")
        _require(self.u_max is None or 0.0 < self.u_max <= MAX_COMPONENT_A, "ACTOR_U_MAX",
                 f"reward.u_max must be in (0, {MAX_COMPONENT_A}]")
        _require(self.direction_weight == 0.0, "REWARD_DIRECTION_REMOVED", "independent direction reward removed")
        _require(min(self.c_ref, self.l_max, self.l_ref, self.d_ref) > 0.0 and self.max_consecutive_soft >= 1
                 and self.max_total_soft >= 1, "REWARD_SCALE", "scales > 0 and soft breakers >= 1")

    def to_teacher_config(self) -> RPTeacherConfig:
        """Project onto the core reward/teacher config (single source of the formula)."""
        return RPTeacherConfig(
            spec=self.spec.replace("rp_reward", "rp_teacher"), w_progress=self.progress_weight,
            w_perp=self.perp_weight, w_path=self.path_weight, path_cap=self.path_cap, c_step=self.step_cost,
            maxiter_soft_penalty=self.maxiter_soft_penalty, physical_abort_penalty=self.physical_abort_penalty,
            success_bonus=self.success_bonus, w_direction=self.direction_weight, l_max=self.l_max, l_ref=self.l_ref,
            d_ref=self.d_ref, c_ref=self.c_ref, kappa=self.kappa, hs=self.h_s, d0=self.d0)

    def alignment_config(self) -> CausalAlignmentConfig:
        return CausalAlignmentConfig(window=self.window, jump=self.jump, backtrack=self.backtrack)

    @property
    def spec_sha256(self) -> str:
        return _config_hash(self)

@dataclass(frozen=True, slots=True)
class RPBudgetSpec(_Config):
    """Frozen per-episode budget (required; no defaults)."""

    steps: int
    gradient_calls: int
    cpu_seconds: float
    wall_seconds: float

    def __post_init__(self) -> None:
        _require(self.steps >= 1 and self.gradient_calls >= 1, "BUDGET_INVALID", "steps/gradient_calls >= 1")
        _require(self.cpu_seconds > 0.0 and self.wall_seconds > 0.0, "BUDGET_INVALID", "seconds > 0")

@dataclass(frozen=True, slots=True)
class RPRolloutConfig(_Config):
    """Collection: ``episodes_per_batch`` B (caller side), ``orca_workers`` W (backend)."""

    budget: RPBudgetSpec
    episodes_per_batch: int
    orca_workers: int
    max_steps: int = MAX_STEPS
    fixed_mask: bool = True
    seed: int = 17

    def __post_init__(self) -> None:
        _require(self.episodes_per_batch >= 1, "ROLLOUT_B", "episodes_per_batch (B) must be >= 1")
        _require(self.orca_workers >= 1, "ROLLOUT_W", "orca_workers (W) must be >= 1")
        _require(1 <= self.max_steps <= MAX_STEPS, "ROLLOUT_MAX_STEPS",
                 f"max_steps must be in [1, {MAX_STEPS}]")
        _require(self.fixed_mask, "ROLLOUT_FIXED_MASK", "the active mask must stay fixed in an episode")
        _require(self.budget.steps >= self.max_steps, "ROLLOUT_BUDGET", "budget.steps >= max_steps")

@dataclass(frozen=True, slots=True)
class RPResourceConfig(_Config):
    """Host resources / cadence (``iterations`` is the PPO iteration budget)."""

    cpu_threads: int = 1
    wall_hours: float = 24.0
    checkpoint_every: int = 1
    iterations: int = 10
    host_commit_floor_gib: float = 2.0
    vmmem_peak_gib: float = 16.0
    circuit_break_commit_gib: float = 1.0

    def __post_init__(self) -> None:
        _require(self.cpu_threads >= 1 and self.wall_hours > 0.0, "RESOURCE_INVALID", "threads >= 1, hours > 0")
        _require(self.checkpoint_every >= 1 and self.iterations >= 1, "RESOURCE_INVALID", "cadence >= 1")
        _require(self.host_commit_floor_gib > 0.0 and self.vmmem_peak_gib > 0.0
                 and self.circuit_break_commit_gib > 0.0, "RESOURCE_INVALID", "memory floors must be > 0")

@dataclass(frozen=True, slots=True)
class RPReferenceConfig(_Config):
    """Frozen V6 reference checkpoints (MOVE required, PROCESS optional)."""

    move_checkpoint: str
    process_checkpoint: str | None = None
    move_sha256: str | None = None
    process_sha256: str | None = None
    qc_schema: str = "eg11"
    seed: int = 17
    kind: str = "dual_decoder"

    def __post_init__(self) -> None:
        _require(bool(self.move_checkpoint), "REFERENCE_MOVE", "move_checkpoint is required")
        _require(self.qc_schema in QC_SCHEMAS, "REFERENCE_QC", f"qc_schema must be in {QC_SCHEMAS}")
        _require(self.kind in ("dual_decoder", "dummy"), "REFERENCE_KIND", "kind dual_decoder|dummy")

@dataclass(frozen=True, slots=True)
class RPRunConfig(_Config):
    """Top-level RP-RL run configuration."""

    run_id: str
    rollout: RPRolloutConfig
    physics: RPPhysicsConfig = RPPhysicsConfig()
    actor: RPActorConfig = RPActorConfig(u_max=MAX_COMPONENT_A)
    critic: RPCriticConfig = RPCriticConfig()
    ppo: RPPPOConfig = RPPPOConfig()
    reward: RPRewardConfig = RPRewardConfig()
    resource: RPResourceConfig = RPResourceConfig()
    reference: RPReferenceConfig = RPReferenceConfig(move_checkpoint="dummy")
    backend_kind: str = "fake"
    seed: int = 17
    outputs_root: str = "outputs/v7/runs"
    #: Day-2 training lock (sha256 of ``TEACHER_SUBSET_FILE``); part of the config hash.
    teacher_subset_sha256: str | None = None

    def __post_init__(self) -> None:
        _require(bool(self.run_id.strip()), "RUN_ID", "run_id is required")
        _require(self.backend_kind in BACKEND_KINDS, "RUN_BACKEND",
                 f"backend_kind must be in {BACKEND_KINDS}")

    def to_payload(self) -> dict[str, JSONValue]:
        return {"schema_version": CONFIG_SCHEMA_VERSION,
                **{f.name: _payload_of(getattr(self, f.name)) for f in fields(self)}}

    @property
    def config_hash(self) -> str:
        return _config_hash(self)

    @classmethod
    def from_payload(cls, payload: Mapping[str, JSONValue], **overrides: Any) -> "RPRunConfig":
        """``payload`` is the YAML ``training.rl`` block; the other names are keyword overrides."""
        body = {k: v for k, v in payload.items() if k != "schema_version"}
        if "schema_version" in payload:
            _require(payload["schema_version"] == CONFIG_SCHEMA_VERSION, "CONFIG_SCHEMA",
                     f"expected {CONFIG_SCHEMA_VERSION}")
        body.update(overrides)
        physics = body.get("physics")
        if isinstance(physics, Mapping) and "backend_kind" not in body:
            body["backend_kind"] = physics.get("backend", "fake")
        return _from_payload(cls, body)

__all__ = [
    "BACKEND_KINDS", "CONFIG_SCHEMA_VERSION", "CANDIDATE_RULES", "QC_SCHEMAS",
    "TEACHER_SUBSET_FILE", "TEACHER_SUBSET_SHA256",
    "RPActorConfig", "RPBudgetSpec", "RPCriticConfig", "RPConfigError",
    "RPPhysicsConfig", "RPPPOConfig", "RPReferenceConfig", "RPResourceConfig",
    "RPRewardConfig", "RPRolloutConfig", "RPRunConfig",
]
