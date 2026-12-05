"""PR07 (Integrator wiring): run RP-RL through the single runner and trainer.

``runner.py`` dispatches ``model.kind == "rp_rl"`` here for train / eval / smoke.
The backward / optimizer-step site stays :class:`pes2ts_v5.training.trainer.V5Trainer`
(``RPTrainer`` subclasses it and only rebuilds the optimizer from the trainable
parameter groups).  Episode collection runs in a thread pool bounded by the
backend worker count ``W`` (the backend's own semaphore is the hard limit);
the PPO batch size ``B`` is independent.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from pes2ts_core.contracts.rp_actions import ACTION_STD_A, RPPhysicalStateV1
from pes2ts_core.contracts.rp_records import RPTeacherRecordV1, canonical_sha256
from pes2ts_core.evaluation.causal_alignment import CausalAlignmentConfig
from pes2ts_core.evaluation.curve_metrics import RPTeacherConfig, step_teacher
from pes2ts_core.evaluation.global_alignment import GlobalAlignmentConfig
from pes2ts_core.evaluation.irc_curve import IRCCurveBundle, rigid_transform
from pes2ts_core.generation.planning.rp_fake_backend import FakeRelaxBackend
from pes2ts_core.generation.planning.rp_shield import shield_action
from pes2ts_core.integration.local_orca import LocalOrcaRelaxBackend
from pes2ts_core.utils.hashing import sha256_file
from pes2ts_data.readers.rp_teacher import RPTeacherReader
from pes2ts_v5.configs.rl import TEACHER_SUBSET_FILE, TEACHER_SUBSET_SHA256, RPRunConfig
from pes2ts_v5.configs.schema import ExperimentConfig
from pes2ts_v5.data.forward_view_build import IntentRecord
from pes2ts_v5.data.rp_rollout import FakeTeacher, collect_episode
from pes2ts_v5.training.rl_runner import (
    build_model,
    run_rp_eval,
    run_rp_smoke,
    run_rp_train,
)
from pes2ts_v5.training.trainer import TrainConfig, V5Trainer

FROZEN_V6_MOVE = "outputs/v5/runs/eg11_m00_s17/checkpoints/dual-decoder-qc-eg11-m00-s17/best.pt"
FROZEN_V6_PROCESS = "outputs/v5/runs/eg11_p00_s17/checkpoints/dual-decoder-qc-eg11-p00-s17/best.pt"
INPUTS_MANIFEST = "outputs/v7/inputs/rp_inputs_5k_v1/manifest.json"
TEACHER_DIR = "outputs/v7/inputs/teacher_train_v1"


class RPDispatchError(RuntimeError):
    """Typed dispatch failure (config / inputs / backend)."""


def rp_run_config(exp: ExperimentConfig, *, outputs_root: str = "outputs/v7/runs") -> RPRunConfig:
    """Project the experiment YAML (``training.rl`` + rp_rl_extras) onto RPRunConfig."""
    extras = exp.rp_rl_extras or {}
    payload: dict[str, Any] = dict(exp.training.rl or {})
    if "resources" in payload:  # YAML spelling -> dataclass field ``resource``
        payload["resource"] = payload.pop("resources")
    backend = (extras.get("physics") or {}).get("backend") or payload.get("physics", {}).get("backend", "fake")
    checkpoint = (extras.get("model") or {}).get("checkpoint")
    if checkpoint in (None, "dummy"):
        kind, move = "dummy", "dummy"
    else:
        kind, move = "dual_decoder", str(checkpoint)
    reference = {"move_checkpoint": move, "kind": kind, "qc_schema": "eg11", "seed": exp.seed,
                 "process_checkpoint": None if kind == "dummy" else FROZEN_V6_PROCESS}
    if "u_max" in payload.get("reward", {}):  # YAML mirror -> canonical actor cap
        payload.setdefault("actor", {})["u_max"] = float(payload["reward"]["u_max"])
    return RPRunConfig.from_payload(payload, run_id=exp.experiment_id, reference=reference,
                                   backend_kind=backend, seed=exp.seed, outputs_root=outputs_root,
                                   teacher_subset_sha256=TEACHER_SUBSET_SHA256)


def _grad_norm(module) -> float:
    """L2 norm over the gradients present on ``module`` (0.0 when none)."""
    return sum(float(p.grad.detach().pow(2).sum()) for p in module.parameters() if p.grad is not None) ** 0.5


class RPTrainer(V5Trainer):
    """V5Trainer whose optimizer holds ONLY the trainable actor/critic groups."""

    def __init__(self, model, config: RPRunConfig, *, exp: ExperimentConfig, out_dir: Path):
        tcfg = exp.training
        train_cfg = TrainConfig(batch_size=1, lr=config.ppo.actor_lr, weight_decay=0.0,
                                grad_clip=0.5, max_epochs=1, patience=0, seed=exp.seed,
                                device=tcfg.device, cpu_threads=tcfg.cpu_threads, amp=False,
                                ema_decay=None)
        super().__init__(model, None, train_cfg, out_dir=out_dir, experiment_id=exp.experiment_id,
                         validate_contract=False)  # type: ignore[arg-type]
        # AdamW's own default is weight_decay=1e-2: pass the configured value explicitly,
        # otherwise parameters with an exactly-zero gradient still decay (a false
        # "policy_version changed" signal while the actor output never moves).
        self.optimizer = torch.optim.AdamW(model.parameter_groups(config.ppo.actor_lr,
                                                                  config.ppo.critic_lr),
                                           weight_decay=float(train_cfg.weight_decay))
        self.rp_config = config
        self.last_grad_norms: dict[str, float] | None = None

    def backward_step(self, loss: torch.Tensor) -> None:
        if not bool(torch.isfinite(loss)):
            raise RPDispatchError("NONFINITE_LOSS", f"loss is {loss.item()}; typed abort (no silent skip)")
        self.optimizer.zero_grad(set_to_none=True)
        self._backward(loss)
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        if grads and not all(bool(torch.isfinite(g).all()) for g in grads):
            raise RPDispatchError("NONFINITE_GRADIENT", "non-finite gradient; typed abort")
        self.last_grad_norms = {"actor": _grad_norm(self.model.actor), "critic": _grad_norm(self.model.critic)}
        self.model.assert_frozen_gradients_clean()
        self._optimizer_step()

    def step_metrics(self) -> dict[str, float] | None:
        """Per-step gradient norms captured between backward and optimizer step."""
        return self.last_grad_norms

    def _check_contract(self, batch, metas) -> None:  # RP batches are torch tensors
        return None


def make_collector(workers: int) -> Callable:
    """Thread-pool episode collector (W-bounded); model stays frozen in eval mode."""
    def collect(model, backend, config, states0, intents, teacher, *, role, iteration, n):
        def one(b: int):
            st = states0[(iteration * n + b) % len(states0)]
            return collect_episode(model, st, backend, config=config, intent=intents[st.reaction_id],
                                   teacher=teacher, shield=_shield, role=role)
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            return list(pool.map(one, range(n)))
    return collect


def _shield(state: RPPhysicalStateV1, sampled: np.ndarray):
    """Legality only (Agent A's chemical shield); log-prob is computed from the policy."""
    return shield_action(state, state.action_space(), sampled, mean=np.zeros_like(sampled),
                         std=ACTION_STD_A)


class FakeInputsBackend(FakeRelaxBackend):
    """Fake backend for real cohort geometries: the proposed frame is the well centre."""

    kind = "fake"

    def __init__(self, **kw) -> None:
        super().__init__(target_xyz=np.zeros((1, 3)), **kw)

    def submit(self, request):  # type: ignore[override]
        self.target_xyz = np.asarray(request["source"]["xyz"], dtype=np.float64)  # type: ignore[index]
        return super().submit(request)


class RPTeacher:
    """Bundles B's causal teacher: per reaction the IRC branch whose endpoint is the
    reactant, traversed in reverse (s = 0 at the start), from the frozen bundle dir.

    Reward schema v2 comes from the run config (``reward.to_teacher_config()``).
    Day-2 lock: a reaction without a bundle is a hard ``TEACHER_MISSING`` error --
    never a silent zero reward.
    """

    def __init__(self, bundle_root: str | Path, *, reward=None, config: RPTeacherConfig | None = None,
                 alignment: CausalAlignmentConfig | None = None):
        self.root = Path(bundle_root)
        self.config = config or (reward.to_teacher_config() if reward is not None else RPTeacherConfig())
        self.alignment = alignment or (reward.alignment_config() if reward is not None else CausalAlignmentConfig())
        self.global_alignment = GlobalAlignmentConfig()
        self._reader = RPTeacherReader(self.root)
        self._cache: dict[str, Any] = {}
        self._by_reaction: dict[str, list[str]] = {}
        for ref in self._ids():
            self._by_reaction.setdefault(ref.split("::")[0], []).append(ref)

    def _ids(self) -> tuple:
        ids = self._reader.reference_ids
        return ids() if callable(ids) else tuple(ids)

    def has(self, reaction_id: str) -> bool:
        return reaction_id in self._by_reaction

    def bundle(self, state: RPPhysicalStateV1):
        rid = state.reaction_id
        if rid not in self._cache:
            best = None
            for ref in self._by_reaction.get(rid, ()):
                loaded = self._reader.load(ref)
                end = loaded.curve.frames[-1]
                rot, tr = rigid_transform(end, state.xyz)
                rmsd = float(np.sqrt((((end @ rot.T + tr) - state.xyz) ** 2).sum() / len(end)))
                if best is None or rmsd < best[0]:
                    best = (rmsd, loaded)
            self._cache[rid] = None if best is None else IRCCurveBundle(
                curve=best[1].curve.reversed(), reference_irc_id=best[1].reference_irc_id + "|reversed",
                method=best[1].method, bundle_sha256=best[1].bundle_sha256,
                reference_access_log_ref=best[1].reference_access_log_ref)
        return self._cache[rid]

    def __call__(self, transitions, state: RPPhysicalStateV1) -> RPTeacherRecordV1 | None:
        ref = self.bundle(state)
        if ref is None:
            raise RPDispatchError("TEACHER_MISSING",
                                  f"{state.reaction_id} has no IRC bundle (Day-2 lock: never a silent 0 reward)")
        prefix = {"xyz": [t.xyz_before for t in transitions] + [state.xyz],
                  "active_mask": state.mask, "atomic_numbers": state.atomic_numbers,
                  "step_cost": [float(t.n_gradient_eval or 0) for t in transitions],
                  "step_status": [t.step_status for t in transitions]}
        return step_teacher(ref, prefix, alignment=self.alignment, config=self.config)


def teacher_subset(part: str = "train") -> tuple[list[str], dict[str, Any]]:
    """Frozen teacher-complete subset (``config/registry/rp_teacher_train_subset_v1.json``).

    ``part="train"`` -> the 2,543 PPO reactions, ``"validation"`` -> the 128
    held-out reactions used by every paired / periodic evaluation.
    """
    path = Path(TEACHER_SUBSET_FILE)
    if sha256_file(path) != TEACHER_SUBSET_SHA256:
        raise RPDispatchError("TEACHER_SUBSET_TAMPERED", f"{path} does not match the frozen sha256")
    doc = json.loads(path.read_text(encoding="utf-8"))
    return list(doc["partition"][f"{part}_reaction_ids"]), doc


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


def build_backend(config: RPRunConfig, launcher=None, *, evidence_dir=None):
    if config.backend_kind != "fake":
        return LocalOrcaRelaxBackend(launcher=launcher, max_workers=int(config.rollout.orca_workers),
                                     evidence_dir=evidence_dir, seed=config.seed)
    return FakeInputsBackend(name="fake_inputs", residual=0.05)


def _prepare(exp: ExperimentConfig, *, role: str = "interaction_train", inputs_dir=None,
             part: str = "train"):
    """Project config + load the locked cohort inputs for ``part`` of the teacher subset.

    Real runs are locked to the frozen teacher-complete subset (train part for PPO,
    validation part for evaluation); a locked reaction without a bundle is a hard
    error.  No truth access happens here (the teacher bundles are read lazily).
    """
    config = rp_run_config(exp)
    manifest = Path(inputs_dir or INPUTS_MANIFEST)
    states, intents = [], {}
    if manifest.is_file():
        try:
            from pes2ts_data.readers.rp_inputs import load_rp_inputs
        except ModuleNotFoundError:  # loader still lives in ingest (pre-split)
            from pes2ts_data.ingest.rp_inputs import load_rp_inputs

        states, intents = load_rp_inputs(manifest.parent, roles=(role,))
    if config.backend_kind != "fake":
        if not Path(TEACHER_DIR).is_dir():
            raise RPDispatchError("TEACHER_DIR_MISSING", f"real runs need the frozen bundles at {TEACHER_DIR}")
        locked, _ = teacher_subset(part)
        teacher = RPTeacher(TEACHER_DIR, reward=config.reward)
        wanted = set(locked)
        missing = sorted(s.reaction_id for s in states if s.reaction_id in wanted and not teacher.has(s.reaction_id))
        if missing:
            raise RPDispatchError("TEACHER_MISSING", f"{len(missing)} locked reactions lack a bundle, e.g. {missing[:3]}")
        states = [s for s in states if s.reaction_id in wanted]
    if not states:
        if config.backend_kind != "fake":
            raise RPDispatchError("INPUTS_MISSING", f"real runs need non-empty inputs at {manifest}")
        states, intents = _smoke_inputs()  # engineering runs before the cohort inputs exist
    if len(states) < int(config.rollout.episodes_per_batch):
        raise RPDispatchError("INPUTS_TOO_FEW", f"{len(states)} states < B")
    return config, states, intents


def run_rp_train_cmd(exp: ExperimentConfig, *, resume=None, out_dir=None, device=None) -> dict:
    config, states, intents = _prepare(exp)
    run_root = Path(out_dir or config.outputs_root) / config.run_id
    model = build_model(config)
    trainer = RPTrainer(model, config, exp=exp, out_dir=run_root)
    # The fake engineering loop needs a reward signal too: without a teacher every
    # advantage is zero and the actor can never move (V7.0 P0, 2026-12-05).
    teacher = RPTeacher(TEACHER_DIR, reward=config.reward) if config.backend_kind != "fake" else CohortFakeTeacher()
    return run_rp_train(config, model=model, backend=build_backend(config, evidence_dir=run_root / "evidence"),
                        states0=states, intents=intents, backward_step=trainer.backward_step, teacher=teacher,
                        optimizer_state=trainer.optimizer.state_dict,
                        load_optimizer_state=trainer.optimizer.load_state_dict, resume_from=resume,
                        checkpoint_dir=run_root / "checkpoints", step_metrics=trainer.step_metrics,
                        collector=make_collector(config.rollout.orca_workers),
                        manifest_extra=run_manifest_extra(config, "train", len(states)))


def run_manifest_extra(config: RPRunConfig, part: str, n_states: int) -> dict[str, Any]:
    """Day-2 locks written into every run manifest (subset + frozen reward scales)."""
    _, subset = teacher_subset(part)
    reward = config.reward.to_payload()
    return {"teacher_subset_file": TEACHER_SUBSET_FILE, "teacher_subset_sha256": TEACHER_SUBSET_SHA256,
            "teacher_subset_part": part, "teacher_subset_n_reactions": n_states,
            "teacher_subset_source_sha256": subset["bundle_manifest_sha256"],
            "reward_scales_file": "config/registry/rp_reward_scales_v1.json",
            "reward_scales": {k: reward[k] for k in ("l_max", "l_ref", "d_ref", "c_ref", "physical_abort_penalty",
                                                      "max_consecutive_soft", "max_total_soft")},
            "normalize_reward_online": False}


def run_rp_eval_cmd(exp: ExperimentConfig, *, out_dir=None) -> dict:
    config, states, intents = _prepare(exp, part="validation")
    model = build_model(config)
    ckpts = Path(out_dir or config.outputs_root) / config.run_id / "checkpoints"
    latest = sorted(ckpts.glob("iter*.pt")) if ckpts.is_dir() else []
    if latest:
        model.load_checkpoint(latest[-1])
    teacher = RPTeacher(TEACHER_DIR, reward=config.reward) if config.backend_kind != "fake" else CohortFakeTeacher()
    return run_rp_eval(config, model=model, backend=build_backend(config), states0=states,
                       intents=intents, teacher=teacher)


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


def run_rp_smoke_cmd(exp: ExperimentConfig, *, out_dir=None) -> dict:
    states, intents = _smoke_inputs()
    config = rp_run_config(exp)
    run_root = Path(out_dir or config.outputs_root) / config.run_id
    return run_rp_smoke(config, states0=states, intents=intents, backward_step=None,
                        backend=FakeRelaxBackend(target_xyz=_SMOKE_XYZ, name="fake_smoke", residual=0.05),
                        checkpoint_dir=run_root / "checkpoints", outputs_root=config.outputs_root)


