
from __future__ import annotations

import json
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from pes2ts_v5.data.contracts import (
    contract_backend,
    contract_version,
    provenance_tokens,
    to_sequence_batches,
    validate_sequence_batch,
)
from pes2ts_v5.evaluation.single_step import evaluate_model_batches
from pes2ts_v5.training._util import (
    json_safe,
    param_count,
    resolve_device,
    set_seed,
    utc_now,
    weights_sha256,
)
from pes2ts_v5.training.callbacks import Callback, TrainerState

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pes2ts_v5.configs.schema import ExperimentConfig

__all__ = [
    "DualDecoderTrainConfig",
    "DualDecoderTrainer",
    "TrainConfig",
    "V5Trainer",
    "preflight_dual_decoder",
    "preflight_forward_backward",
    "resolve_device",
    "set_seed",
    "weights_sha256",
]

def _optimizer_for(name: str) -> type[torch.optim.Optimizer]:
    key = str(name or "adamw").strip().lower()
    table: dict[str, type[torch.optim.Optimizer]] = {
        "adamw": torch.optim.AdamW,
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
    }
    if key not in table:
        raise ValueError(f"unknown optimizer {name!r}; choices={sorted(table)}")
    return table[key]

@dataclass
class TrainConfig:

    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    grad_accum: int = 1
    max_epochs: int = 5
    patience: int = 3
    seed: int = 17
    device: str = "auto"
    history_len: int = 16
    subset_fraction: float = 1.0
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    loss_weights: dict = field(default_factory=lambda: {
        "move": 1.0, "process": 0.5, "progress": 0.2, "trust": 0.2})
    cpu_threads: int = 1
    amp: bool = False
    ema_decay: float | None = None
    optimizer: str = "adamw"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_experiment(
        cls,
        cfg: "ExperimentConfig",
        **overrides: Any,
    ) -> "TrainConfig":
        from pes2ts_v5.losses.components import legacy_loss_weights

        training = cfg.training
        optimizer = training.optimizer
        kwargs: dict[str, Any] = {
            "batch_size": int(training.batch_size),
            "lr": float(optimizer.lr if optimizer.lr is not None else training.lr),
            "weight_decay": float(
                optimizer.weight_decay
                if optimizer.weight_decay is not None else training.weight_decay),
            "grad_clip": float(training.grad_clip),
            "grad_accum": int(training.grad_accum),
            "max_epochs": int(training.epochs),
            "patience": int(training.patience),
            "seed": int(cfg.seed),
            "device": str(training.device),
            "cpu_threads": int(training.cpu_threads),
            "amp": bool(training.amp),
            "ema_decay": training.ema_decay,
            "optimizer": str(optimizer.name),
            "loss_weights": legacy_loss_weights(cfg.loss),
        }
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in kwargs.items() if k in known})

class V5Trainer:

    def __init__(
        self,
        model: torch.nn.Module,
        dataset,
        cfg: TrainConfig,
        *,
        train_split: str = "train",
        val_split: str = "valid",
        out_dir: str | Path | None = None,
        experiment_id: str = "exp",
        callbacks: list[Callback] | None = None,
        loss_fn: nn.Module | None = None,
        config_hash: str = "",
        provenance: dict | None = None,
        validate_contract: bool = True,
    ):
        self.model = model
        self.dataset = dataset
        self.cfg = cfg
        self.train_split = train_split
        self.val_split = val_split
        self.out_dir = Path(out_dir) if out_dir else None
        self.experiment_id = experiment_id
        self.device = resolve_device(cfg.device)
        self.model.to(self.device)
        set_seed(cfg.seed)
        if cfg.cpu_threads != 0:
            torch.set_num_threads(int(cfg.cpu_threads))

        optimizer_cls = _optimizer_for(cfg.optimizer)
        self.optimizer = optimizer_cls(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        self._amp_requested = bool(cfg.amp)
        self._amp_enabled = bool(cfg.amp) and self.device.type == "cuda"
        self._amp_reason = ""
        if self._amp_requested and not self._amp_enabled:
            self._amp_reason = (
                "AMP requested but device is CPU; disabled (no CPU autocast in "
                "this engine — V5.6 computes in float32)")
            warnings.warn(self._amp_reason, RuntimeWarning, stacklevel=2)
        self._scaler = None
        if self._amp_enabled:  # pragma: no cover - CPU-only environment
            try:
                self._scaler = torch.amp.GradScaler("cuda", enabled=True)
            except (AttributeError, TypeError):
                self._scaler = torch.cuda.amp.GradScaler(enabled=True)

        self._ema_state: dict[str, torch.Tensor] | None = None
        self._raw_state_before_ema: dict[str, torch.Tensor] | None = None
        self.ema_applied = False
        if cfg.ema_decay is not None:
            self._ema_state = {
                name: tensor.detach().clone()
                for name, tensor in self.model.state_dict().items()}

        self.callbacks: list[Callback] = list(callbacks or [])
        self._has_checkpoint_callback = any(
            bool(getattr(cb, "handles_checkpoints", False)) for cb in self.callbacks)
        self.loss_fn = loss_fn
        self.config_hash = str(config_hash or "")
        self.provenance: dict = dict(provenance or {})
        self.validate_contract = bool(validate_contract)
        self.contract_backend = contract_backend()
        self.contract_version = contract_version()
        self.last_sequence_batch: Any = None
        self.last_sequence_batches: list[Any] = []
        self.last_validation_report: dict = {}
        self.last_validation_reports: list[dict] = []
        self.contract_fields = frozenset(
            getattr(model, "REQUIRED_FIELDS", ()) or
            getattr(model, "required_fields", ()) or ())

        self.history: list[dict] = []
        self.best_val_loss = float("inf")
        self.best_epoch = -1
        self.start_epoch = 0
        self.state = self._make_state()

    def _make_state(self) -> TrainerState:
        return TrainerState(
            experiment_id=self.experiment_id,
            seed=int(self.cfg.seed),
            device=str(self.device),
            max_epochs=int(self.cfg.max_epochs),
            batch_size=int(self.cfg.batch_size),
            params=param_count(self.model),
            config_hash=self.config_hash,
            dataset_hash=str(getattr(self.dataset, "dataset_hash", "") or ""),
            dataset_version=str(getattr(self.dataset, "dataset_version", "") or ""),
            out_dir=self.out_dir,
            model=self.model,
            optimizer=self.optimizer,
            trainer=self,
            started_at=utc_now(),
            extra={"provenance": json_safe(self.provenance),
                   "loss_components": self._loss_components(),
                   "contract": {"backend": self.contract_backend,
                                "version": self.contract_version}},
        )

    def _loss_components(self) -> list[dict]:
        describe = getattr(self.loss_fn, "describe", None)
        return list(describe()) if callable(describe) else []

    def _fire(self, hook: str) -> None:
        for callback in self.callbacks:
            getattr(callback, hook)(self.state)

    def _check_contract(self, batch, metas) -> None:
        metas = list(metas or [])
        tokens = provenance_tokens(metas, len(metas))
        batches = to_sequence_batches(batch, provenance_id=tokens)
        reports = [validate_sequence_batch(item, self.contract_fields)
                   for item in batches]
        self.last_sequence_batches = batches
        self.last_sequence_batch = batches[0] if batches else None
        self.last_validation_reports = reports
        self.last_validation_report = reports[0] if reports else {}

    def _with_contract(self, batches):
        for batch, metas in batches:
            if self.validate_contract:
                self._check_contract(batch, metas)
            yield batch, metas

    def _train_batches(self):
        return self._with_contract(self.dataset.iter_batches(
            self.train_split, batch_size=self.cfg.batch_size, shuffle=True,
            seed=self.cfg.seed, fraction=self.cfg.subset_fraction,
            max_batches=self.cfg.max_train_batches, drop_last=False))

    def _val_batches(self):
        return self._with_contract(self.dataset.iter_batches(
            self.val_split, batch_size=self.cfg.batch_size, shuffle=False,
            seed=self.cfg.seed, fraction=self.cfg.subset_fraction,
            max_batches=self.cfg.max_val_batches, drop_last=False))

    @staticmethod
    def _to_device(batch: dict, device) -> dict:
        return {k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in batch.items()}

    def _loss_parts(self, out: dict, batch: dict) -> dict:
        if self.loss_fn is not None:
            return self.loss_fn(out, batch)
        return self.model.losses(out, batch, self.cfg.loss_weights)

    def _autocast(self):
        if self._amp_enabled:  # pragma: no cover - CPU-only environment
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return _NullContext()

    def _backward(self, loss: torch.Tensor) -> None:
        if self._scaler is not None:  # pragma: no cover - CPU-only environment
            self._scaler.scale(loss).backward()
        else:
            loss.backward()

    def _optimizer_step(self) -> None:
        if self._scaler is not None:  # pragma: no cover - CPU-only environment
            self._scaler.unscale_(self.optimizer)
            if self.cfg.grad_clip:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self._scaler.step(self.optimizer)
            self._scaler.update()
        else:
            if self.cfg.grad_clip:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _ema_update(self) -> None:
        if self._ema_state is None:
            return
        decay = float(self.cfg.ema_decay or 0.0)
        with torch.no_grad():
            for name, tensor in self.model.state_dict().items():
                shadow = self._ema_state.get(name)
                if shadow is None:
                    self._ema_state[name] = tensor.detach().clone()
                elif tensor.dtype.is_floating_point:
                    shadow.mul_(decay).add_(tensor.detach(), alpha=1.0 - decay)
                else:
                    shadow.copy_(tensor.detach())

    def apply_ema(self) -> bool:
        if self._ema_state is None:
            return False
        self.model.load_state_dict(self._ema_state)
        self.ema_applied = True
        return True

    def restore_pre_ema_weights(self) -> bool:
        if self._raw_state_before_ema is None:
            return False
        self.model.load_state_dict(self._raw_state_before_ema)
        self.ema_applied = False
        return True

    def ema_state(self) -> dict[str, torch.Tensor] | None:
        return self._ema_state

    def _apply_ema(self) -> bool:
        return self.apply_ema()

    def current_lr(self) -> float:
        if not self.optimizer.param_groups:
            return float(self.cfg.lr)
        return float(self.optimizer.param_groups[0]["lr"])

    def train(self) -> dict:
        t0 = time.time()
        stale = 0
        stopped = False
        state = self.state
        state.started_at = utc_now()
        self._fire("on_train_begin")
        for epoch in range(self.start_epoch, self.cfg.max_epochs):
            epoch_t0 = time.time()
            self.model.train()
            losses: list[float] = []
            self.optimizer.zero_grad(set_to_none=True)
            n_batches = 0
            state.epoch = epoch + 1
            state.epoch_step = 0
            self._fire("on_epoch_begin")
            for step, (batch, _meta) in enumerate(self._train_batches()):
                batch = self._to_device(batch, self.device)
                with self._autocast():
                    out = self.model(batch)
                    parts = self._loss_parts(out, batch)
                    loss = parts["total"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite loss at epoch {epoch} step {step}: {float(loss)}")
                self._backward(loss / max(self.cfg.grad_accum, 1))
                n_batches += 1
                accum = max(self.cfg.grad_accum, 1)
                if (step + 1) % accum == 0:
                    self._optimizer_step()
                    state.global_step += 1
                    if self._ema_state is not None:
                        self._ema_update()
                losses.append(float(loss.detach().cpu()))
                state.epoch_step = n_batches
                state.train_loss = float(np.mean(losses))
                state.elapsed_s = time.time() - t0
                self._fire("on_batch_end")
            if n_batches == 0:
                raise RuntimeError(f"no training batches for split {self.train_split!r}")
            accum = max(self.cfg.grad_accum, 1)
            if n_batches % accum != 0:  # flush the tail of a partial accumulation window
                self._optimizer_step()
                state.global_step += 1
                if self._ema_state is not None:
                    self._ema_update()

            val_metrics = self.evaluate()
            val_loss = float(val_metrics.get("val_loss", float("nan")))
            record = {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "val_loss": val_loss,
                "val_move_rmse": val_metrics.get("move_rmse"),
                "val_move_cosine": val_metrics.get("move_cosine"),
                "n_train_batches": n_batches,
                "elapsed_s": round(time.time() - t0, 2),
            }
            self.history.append(record)
            improved = bool(np.isfinite(val_loss) and val_loss < self.best_val_loss - 1e-8)
            if improved:
                self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                stale = 0
            else:
                stale += 1

            state.history = self.history
            state.train_loss = record["train_loss"]
            state.val_loss = val_loss
            state.best_val_loss = self.best_val_loss
            state.best_epoch = self.best_epoch
            state.improved = improved
            state.metrics = dict(val_metrics)
            state.epoch_seconds = time.time() - epoch_t0
            state.elapsed_s = time.time() - t0
            state.extra["lr"] = self.current_lr()

            if not self._has_checkpoint_callback and improved:
                self.save_checkpoint("best.pt", epoch + 1)
            self.save_checkpoint("last.pt", epoch + 1)
            self._fire("on_epoch_end")

            if state.suggested_batch_size and state.suggested_batch_size != self.cfg.batch_size:
                self.cfg.batch_size = int(state.suggested_batch_size)
                state.batch_size = int(self.cfg.batch_size)
                state.metrics["batch_size_reduced_to"] = int(self.cfg.batch_size)
                state.suggested_batch_size = None
            if state.should_stop or stale >= max(self.cfg.patience, 1):
                stopped = True
                break

        ema_applied = False
        if self._ema_state is not None:
            self._raw_state_before_ema = {
                name: tensor.detach().clone()
                for name, tensor in self.model.state_dict().items()}
            ema_applied = self.apply_ema()
            self.save_checkpoint("ema.pt", self.history[-1]["epoch"] if self.history else 0)

        state.elapsed_s = time.time() - t0
        state.metrics["train_seconds"] = round(time.time() - t0, 4)
        self._fire("on_train_end")
        return {
            "experiment_id": self.experiment_id,
            "epochs_run": len(self.history),
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "train_seconds": round(time.time() - t0, 2),
            "device": str(self.device),
            "stopped_early": stopped,
            "optimizer": self.cfg.optimizer,
            "amp": {
                "requested": self._amp_requested,
                "enabled": self._amp_enabled,
                "reason": self._amp_reason,
            },
            "ema": {
                "decay": self.cfg.ema_decay,
                "applied": ema_applied,
                "raw_snapshot": self._raw_state_before_ema is not None,
                "reversible": True,
            },
            "contract": {
                "backend": self.contract_backend,
                "version": self.contract_version,
                "validated": bool(self.validate_contract),
            },
            "config_hash": self.config_hash,
            "dataset_hash": str(getattr(self.dataset, "dataset_hash", "") or ""),
            "callbacks": [cb.name for cb in self.callbacks],
        }

    @torch.no_grad()
    def evaluate(self) -> dict:
        self.model.eval()
        cfg = self.cfg
        batches = list(self._with_contract(self.dataset.iter_batches(
            self.val_split, batch_size=cfg.batch_size, shuffle=False,
            seed=cfg.seed, fraction=cfg.subset_fraction,
            max_batches=cfg.max_val_batches)))
        if not batches:
            return {"val_loss": float("nan"), "move_rmse": float("nan")}
        metrics = evaluate_model_batches(self.model, batches, device=self.device)
        total, n = 0.0, 0
        for batch, _meta in batches:
            batch = self._to_device(batch, self.device)
            out = self.model(batch)
            parts = self._loss_parts(out, batch)
            total += float(parts["total"].detach().cpu())
            n += 1
        metrics["val_loss"] = total / max(n, 1)
        return metrics

    def _checkpoint_dir(self) -> Path | None:
        if self.out_dir is None:
            return None
        path = self.out_dir / "checkpoints" / self.experiment_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_checkpoint(self, name: str, epoch: int) -> Path | None:
        ckpt_dir = self._checkpoint_dir()
        if ckpt_dir is None:
            return None
        path = ckpt_dir / name
        payload = {
            "experiment_id": self.experiment_id,
            "arch": getattr(self.model, "arch", "unknown"),
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "weights_sha256": weights_sha256(self.model),
            "train_config": self.cfg.to_dict(),
            "config_hash": self.config_hash,
            "callbacks": [cb.name for cb in self.callbacks],
            "provenance": json_safe(self.provenance),
            "dataset_hash": getattr(self.dataset, "dataset_hash", ""),
            "dataset_version": getattr(self.dataset, "dataset_version", ""),
            "history": self.history,
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path) -> dict:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        if payload.get("optimizer_state"):
            self.optimizer.load_state_dict(payload["optimizer_state"])
        self.start_epoch = int(payload["epoch"])
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        self.best_epoch = int(payload.get("best_epoch", -1))
        self.history = list(payload.get("history", []))
        state = self.state
        state.history = self.history
        state.best_val_loss = self.best_val_loss
        state.best_epoch = self.best_epoch
        state.epoch = self.start_epoch
        return payload

@dataclass
class DualDecoderTrainConfig:

    max_updates: int = 200
    warmup_updates: int = 0
    val_every: int = 100
    checkpoint_every: int = 500
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 17
    device: str = "auto"
    optimizer: str = "adamw"
    cpu_threads: int = 1
    track: str = "move"
    decoder: str = "M0"
    qc_schema: str = "none"
    qc_groups: tuple[str, ...] = ()
    max_train_batches: int | None = None
    endpoint_pos_weight: str | float = "auto"
    endpoint_label_smoothing: float = 0.0
    checkpoint_metric: str = "val_loss"
    checkpoint_subset: str | None = None
    checkpoint_eval_frames: int = 2048
    mask_aware_metrics: bool = False
    batch_sampling: str = "random32"
    curves_per_batch: int = 8
    frames_per_curve: int = 4
    lambda_rank: float = 0.5
    rank_margin: float = 0.1
    rank_pairs_source: str = "curve_id"
    move_dead_zone_weight: float = 0.0
    rank_warmup_updates: int | None = None
    rank_probe_updates: int = 32
    rank_loss_ratio_target: float = 0.10
    rank_loss_ratio_min: float = 0.05
    rank_loss_ratio_max: float = 0.30

    def to_dict(self) -> dict:
        blob = asdict(self)
        blob["qc_groups"] = list(self.qc_groups)
        return blob

    @classmethod
    def from_experiment(cls, cfg: "ExperimentConfig", *,
                        max_updates: int | None = None) -> "DualDecoderTrainConfig":
        training = cfg.training
        optimizer = training.optimizer
        updates = int(training.max_updates or 200)
        if max_updates is not None:
            updates = int(max_updates)
        return cls(
            max_updates=updates,
            warmup_updates=int(training.warmup_updates or 0),
            val_every=int(training.val_every_updates or 100),
            checkpoint_every=int(training.checkpoint_every_updates or 500),
            batch_size=int(training.batch_size),
            lr=float(optimizer.lr if optimizer.lr is not None else training.lr),
            weight_decay=float(
                optimizer.weight_decay if optimizer.weight_decay is not None
                else training.weight_decay),
            grad_clip=float(training.grad_clip), seed=int(cfg.seed),
            device=str(training.device), optimizer=str(optimizer.name),
            cpu_threads=int(training.cpu_threads), track=str(cfg.model.track),
            decoder=str(cfg.model.decoder), qc_schema=str(cfg.model.qc_schema),
            qc_groups=tuple(cfg.model.qc_groups),
            endpoint_pos_weight=getattr(training, "endpoint_pos_weight",
                                        "auto"),
            endpoint_label_smoothing=float(getattr(
                training, "endpoint_label_smoothing", 0.0)),
            checkpoint_metric=str(getattr(training, "checkpoint_metric",
                                          "val_loss")),
            checkpoint_subset=getattr(training, "checkpoint_subset", None),
            checkpoint_eval_frames=int(getattr(
                training, "checkpoint_eval_frames", 2048)),
            mask_aware_metrics=bool(getattr(training, "mask_aware_metrics",
                                           False)),
            batch_sampling=str(getattr(training, "batch_sampling",
                                       "random32")),
            curves_per_batch=int(getattr(training, "curves_per_batch", 8)),
            frames_per_curve=int(getattr(training, "frames_per_curve", 4)),
            lambda_rank=float(getattr(cfg.loss, "lambda_rank", 0.5)),
            rank_margin=float(getattr(cfg.loss, "rank_margin", 0.1)),
            rank_pairs_source=str(getattr(cfg.loss, "rank_pairs_source",
                                         "curve_id")),
            move_dead_zone_weight=float(getattr(
                cfg.loss, "move_dead_zone_weight", 0.0)),
            rank_warmup_updates=getattr(training, "rank_warmup_updates", None),
            rank_probe_updates=int(getattr(training, "rank_probe_updates", 32)),
            rank_loss_ratio_target=float(getattr(
                training, "rank_loss_ratio_target", 0.10)),
            rank_loss_ratio_min=float(getattr(
                training, "rank_loss_ratio_min", 0.05)),
            rank_loss_ratio_max=float(getattr(
                training, "rank_loss_ratio_max", 0.30)))

def _lr_at_update(update: int, *, warmup: int, peak: float) -> float:
    step = max(int(update), 1)
    if int(warmup) > 0 and step <= int(warmup):
        return float(peak) * (float(step) / float(int(warmup)))
    return float(peak)

class DualDecoderTrainer:

    def __init__(self, model, source, cfg: DualDecoderTrainConfig, *,
                 out_dir: str | Path | None = None,
                 experiment_id: str = "dual", config_hash: str = "",
                 provenance: dict | None = None,
                 callbacks: list | None = None) -> None:
        self.model = model
        self.source = source
        self.cfg = cfg
        self.out_dir = Path(out_dir) if out_dir else None
        self.experiment_id = experiment_id
        self.config_hash = str(config_hash or "")
        self.provenance = dict(provenance or {})
        self.device = resolve_device(cfg.device)
        self.model.to(self.device)
        set_seed(int(cfg.seed))
        if int(cfg.cpu_threads) != 0:
            torch.set_num_threads(int(cfg.cpu_threads))
        optimizer_cls = _optimizer_for(cfg.optimizer)
        self.optimizer = optimizer_cls(
            self.model.parameters(), lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay))
        self.absolute_update = 0
        self.best_val_loss = float("inf")
        self.skipped_updates = 0
        self.history: list[dict] = []
        self._endpoint_pos_weight = 1.0
        self._pos_weight_estimated = False
        # v2.1 rank warm-up + activation-point loss-magnitude probe.  When
        # ``rank_warmup_updates`` is None the legacy behaviour is kept (rank
        # term active from update 1 with the configured lambda_rank).
        self._rank_warmup = (None if cfg.rank_warmup_updates is None
                             else int(cfg.rank_warmup_updates))
        self._rank_probe_updates = int(getattr(cfg, "rank_probe_updates", 32))
        self._lambda_rank_base = float(getattr(cfg, "lambda_rank", 0.5))
        self._lambda_rank_effective = float(self._lambda_rank_base)
        self._rank_probe_samples: list[dict] = []
        self.rank_probe: dict = {
            "status": "NOT_APPLICABLE" if self._rank_warmup is None
            else "PENDING",
            "lambda_rank_base": self._lambda_rank_base,
            "lambda_rank_effective": self._lambda_rank_effective,
            "warmup_updates": self._rank_warmup,
            "probe_updates": self._rank_probe_updates,
            "ratio_definition": "lambda_rank * l_rank / l_q (literal D2)",
            "ratio_weighted_definition":
                "lambda_rank * l_rank / (LAMBDA_Q * l_q) (v2 60-90x diagnostic)",
            "ratio_band": [float(getattr(cfg, "rank_loss_ratio_min", 0.05)),
                           float(getattr(cfg, "rank_loss_ratio_max", 0.30))],
            "ratio_target": float(getattr(cfg, "rank_loss_ratio_target", 0.10)),
        }
        self._best_selection_q = None
        self._selection_cache = None
        self._selection_sha = ""
        self._log_path = None
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = self.out_dir / "train_log.jsonl"
        self.callbacks = list(callbacks or [])
        self._has_checkpoint_callback = any(
            bool(getattr(cb, "handles_checkpoints", False))
            for cb in self.callbacks)
        self.state = self._make_state()

    def _make_state(self) -> TrainerState:
        return TrainerState(
            experiment_id=self.experiment_id, seed=int(self.cfg.seed),
            device=str(self.device), max_epochs=int(self.cfg.max_updates),
            batch_size=int(self.cfg.batch_size),
            params=param_count(self.model), config_hash=self.config_hash,
            dataset_hash=str(getattr(self.source, "dataset_hash", "") or ""),
            dataset_version=str(
                getattr(self.source, "dataset_version", "") or ""),
            out_dir=self.out_dir, model=self.model,
            optimizer=self.optimizer, trainer=self,
            started_at=utc_now(),
            extra={"provenance": json_safe(self.provenance),
                   "kind": "dual_decoder",
                   "track": self.cfg.track,
                   "decoder": self.cfg.decoder})

    def _fire(self, hook: str) -> None:
        for callback in self.callbacks:
            getattr(callback, hook)(self.state)

    def _endpoint_weight(self, batch) -> float:
        mode = getattr(self.cfg, "endpoint_pos_weight", "auto")
        if mode != "auto":
            self._endpoint_pos_weight = float(mode)
            self._pos_weight_estimated = True
            return self._endpoint_pos_weight
        if self._pos_weight_estimated:
            return self._endpoint_pos_weight
        from pes2ts_v5.losses.dual_decoder import estimate_endpoint_pos_weight

        weights = []
        for index in range(min(4, int(getattr(self.source, "n_train", 4) or 4))):
            probe = self.source.draw_train_batch(1 + index)
            weights.append(estimate_endpoint_pos_weight(
                probe.supervision["y_endpoint"].cpu(),
                probe.supervision["endpoint_mask"].cpu()))
        self._endpoint_pos_weight = (float(np.mean(weights)) if weights else 1.0)
        self._pos_weight_estimated = True
        return self._endpoint_pos_weight

    def _move_loss(self, out: dict, batch) -> torch.Tensor:
        from pes2ts_v5.losses.dual_decoder import (
            LAMBDA_COS,
            move_frame_mask,
            move_track_loss,
        )

        supervision = batch.supervision
        return move_track_loss(
            out, y_teacher=supervision["y_teacher"],
            degK=batch.forward_view["degK"][
                batch.forward_view["key_index"].long()],
            key_ptr=_key_ptr_from_batch(batch.forward_view),
            pos=batch.forward_view["pos"],
            key_index=batch.forward_view["key_index"],
            pair_index=supervision["pair_index"],
            frame_mask=move_frame_mask(batch.label_status),
            frame_weight=supervision["frame_weight"],
            lambda_cos=LAMBDA_COS,
            move_dead_zone_weight=float(getattr(
                self.cfg, "move_dead_zone_weight", 0.0)))["loss"]

    def _process_parts(self, out: dict, batch, *,
                       lambda_rank: float | None = None) -> dict:
        from pes2ts_v5.losses.dual_decoder import (
            build_order_pairs,
            process_track_loss,
        )

        supervision = batch.supervision
        if str(getattr(self.cfg, "rank_pairs_source", "curve_id")) == \
                "group_key":
            keys = [str(meta.get("group_key", ""))
                    for meta in batch.frame_meta]
            keys = [key if key else f"curveslot-{i}"
                    for i, key in enumerate(keys)]
        else:
            keys = list(batch.curve_ids)
        order_pairs = build_order_pairs(
            supervision, keys,
            min_gap=0.05, max_pairs=256)
        if lambda_rank is None:
            lambda_rank = float(self._lambda_rank_effective)
        return process_track_loss(
            out, q_true=supervision["q_true"], q_mask=supervision["q_mask"],
            order_pairs=order_pairs,
            y_endpoint=supervision["y_endpoint"],
            endpoint_mask=supervision["endpoint_mask"],
            endpoint_pos_weight=self._endpoint_weight(batch),
            frame_weight=supervision["frame_weight"],
            label_smoothing=float(getattr(
                self.cfg, "endpoint_label_smoothing", 0.0)),
            lambda_rank=float(lambda_rank),
            rank_margin=float(getattr(self.cfg, "rank_margin", 0.1)))

    def _active_loss(self, out: dict, batch) -> torch.Tensor:
        if self.cfg.track == "move":
            return self._move_loss(out, batch)
        return self._process_parts(
            out, batch,
            lambda_rank=self._lambda_rank_at(int(self.absolute_update) + 1)
            )["loss"]

    # ----------------------------------------------------- rank warm-up/probe
    def _lambda_rank_at(self, update: int) -> float:
        """Effective rank weight at ``update`` (0 during warm-up/probe)."""
        if self._rank_warmup is None:
            return float(self._lambda_rank_base)
        if int(update) <= int(self._rank_warmup):
            return 0.0
        if int(update) <= int(self._rank_warmup) + self._rank_probe_updates:
            return 0.0
        return float(self._lambda_rank_effective)

    def _in_rank_probe_window(self, update: int) -> bool:
        if self._rank_warmup is None:
            return False
        return (int(self._rank_warmup) < int(update)
                <= int(self._rank_warmup) + self._rank_probe_updates)

    @staticmethod
    def _ratio_denominator(l_q: float) -> float:
        from pes2ts_v5.losses.dual_decoder import LAMBDA_Q

        return float(LAMBDA_Q) * float(l_q)

    def _observe_rank_probe(self, update: int, parts: dict) -> None:
        l_rank = float(parts["l_rank"].detach().cpu()) if torch.is_tensor(
            parts["l_rank"]) else float(parts["l_rank"])
        l_q = float(parts["l_q"].detach().cpu()) if torch.is_tensor(
            parts["l_q"]) else float(parts["l_q"])
        literal_scale = (l_rank / l_q) if l_q > 0.0 else float("nan")
        weighted_scale = (l_rank / self._ratio_denominator(l_q)
                          if l_q > 0.0 else float("nan"))
        self._rank_probe_samples.append({
            "update": int(update), "l_rank": l_rank, "l_q": l_q,
            "n_rank_pairs": int(parts.get("n_rank_pairs", 0)),
            # scale factors: multiply by lambda_rank to get the loss ratios
            "rank_over_q": literal_scale,
            "rank_over_weighted_q": weighted_scale})

    def _finalize_rank_probe(self, update: int) -> dict:
        """Calibrate lambda_rank at the activation point (fail-closed).

        Two ratios are reported for every sample:

        * literal (the D2 wording)  ``lambda_rank * L_rank / L_q``
        * v2 diagnostic             ``lambda_rank * L_rank / (LAMBDA_Q * L_q)``
          (this is the quantity that measured 60-90x in v2; it equals the
          literal ratio / LAMBDA_Q = 2x the literal ratio because LAMBDA_Q=0.5)

        The hard gate requires BOTH to land in [0.05, 0.30]; since
        ``weighted = 2 * literal`` that is ``literal in [0.05, 0.15]`` and
        ``weighted in [0.10, 0.30]``.  The calibration target is the literal
        ratio 0.10 (= weighted 0.20), i.e. the middle of the intersection.
        """
        import statistics

        band_min = float(getattr(self.cfg, "rank_loss_ratio_min", 0.05))
        band_max = float(getattr(self.cfg, "rank_loss_ratio_max", 0.30))
        target = float(getattr(self.cfg, "rank_loss_ratio_target", 0.10))
        base = float(self._lambda_rank_base)
        samples = [s for s in self._rank_probe_samples
                   if s["rank_over_q"] == s["rank_over_q"]]
        literals = [s["rank_over_q"] for s in samples]
        report = dict(self.rank_probe)
        report.update({
            "status": "PROBED",
            "probe_window": [int(self._rank_warmup) + 1, int(update)],
            "n_samples": int(len(samples)),
            "n_rank_pairs_mean": (float(np.mean([s["n_rank_pairs"]
                                                 for s in samples]))
                                  if samples else 0.0),
            "l_rank_mean": (float(np.mean([s["l_rank"] for s in samples]))
                            if samples else None),
            "l_q_mean": (float(np.mean([s["l_q"] for s in samples]))
                         if samples else None),
            "rank_over_q_median": (float(statistics.median(literals))
                                   if literals else None),
            "rank_over_weighted_q_median": (
                float(statistics.median([s["rank_over_weighted_q"]
                                         for s in samples]))
                if samples else None),
        })
        if not literals or not np.isfinite(statistics.median(literals)):
            report.update({"status": "NO_SIGNAL",
                           "reason": "no finite rank/q ratio during probe",
                           "lambda_rank_effective": base})
            self._lambda_rank_effective = base
            self.rank_probe = report
            self._write_rank_probe(report)
            return report
        scale = float(statistics.median(literals))   # L_rank / L_q
        ratio_lit = base * scale                     # literal at base lambda
        ratio_wgt = ratio_lit / 0.5                  # v2 diagnostic at base
        report["ratio_literal_at_base"] = float(ratio_lit)
        report["ratio_weighted_at_base"] = float(ratio_wgt)
        if ratio_lit > band_max or ratio_wgt > band_max:
            calibrated = base * (target / ratio_lit)
            calibrated = float(min(max(calibrated, 1e-6), base))
            self._lambda_rank_effective = calibrated
            report.update({
                "status": "DOWNSCALED",
                "reason": (f"literal {ratio_lit:.4f} / weighted "
                           f"{ratio_wgt:.4f} exceeds {band_max:.2f}; lambda "
                           f"scaled to target literal {target:.2f}"),
                "lambda_rank_effective": calibrated})
        elif ratio_lit < band_min:
            self._lambda_rank_effective = base
            report.update({
                "status": "BELOW_BAND_KEPT_BASE",
                "reason": (f"literal {ratio_lit:.4f} < min {band_min:.2f}; "
                           "base lambda kept (never scaled above spec; D "
                           "flagged as inert)"),
                "lambda_rank_effective": base})
        else:
            self._lambda_rank_effective = base
            report.update({
                "status": "IN_BAND",
                "reason": (f"literal {ratio_lit:.4f} in "
                           f"[{band_min:.2f}, {band_max:.2f}]"),
                "lambda_rank_effective": base})
        eff = float(self._lambda_rank_effective)
        eff_lit = eff * scale
        eff_wgt = eff_lit / 0.5
        report["ratio_literal_at_effective"] = float(eff_lit)
        report["ratio_weighted_at_effective"] = float(eff_wgt)
        # Analytic re-probe: L_rank does not depend on lambda_rank while the
        # probe runs at weight 0, so both ratios are exactly linear in it.
        report["reprobe_analytic_pass"] = bool(
            band_min <= eff_lit <= band_max and eff_wgt <= band_max)
        report["hard_guard"] = bool(
            band_min <= eff_lit <= band_max and eff_wgt <= band_max)
        if not report["hard_guard"] and (
                ratio_lit > band_max or ratio_wgt > band_max):
            # fail-closed: force the literal ratio to the target if the
            # proportional step somehow missed the band (never scale up).
            eff = float(min(base * (target / ratio_lit), base))
            self._lambda_rank_effective = eff
            eff_lit = eff * scale
            report.update({
                "lambda_rank_effective": eff,
                "ratio_literal_at_effective": float(eff_lit),
                "ratio_weighted_at_effective": float(eff_lit / 0.5),
                "hard_guard": bool(band_min <= eff_lit <= band_max
                                   and eff_lit / 0.5 <= band_max),
                "forced_recalibration": True})
        self.rank_probe = report
        self._write_rank_probe(report)
        return report

    def _write_rank_probe(self, report: dict) -> None:
        if self.out_dir is None:
            return
        payload = dict(report)
        payload["samples"] = list(self._rank_probe_samples)
        path = self.out_dir / "rank_activation_probe.json"
        path.write_text(json.dumps(json_safe(payload), ensure_ascii=False,
                                   indent=1) + "\n", encoding="utf-8")
        self.provenance["rank_activation_probe"] = json_safe(report)

    def _has_supervision(self, batch) -> bool:
        if self.cfg.track == "move":
            from pes2ts_v5.losses.dual_decoder import move_frame_mask

            return bool(move_frame_mask(batch.label_status).any())
        return bool(batch.supervision["endpoint_mask"].any())

    def _selection_positions(self):
        path = getattr(self.cfg, "checkpoint_subset", None)
        if not path:
            return None
        if getattr(self, "_selection_cache", None) is None:
            import hashlib as _hashlib
            from pathlib import Path as _Path

            import numpy as np
            self._selection_cache = np.load(str(_Path(path))).astype(
                np.int64)
            self._selection_sha = _hashlib.sha256(
                self._selection_cache.tobytes()).hexdigest()
        return self._selection_cache

    def _selection_metrics(self) -> dict:
        import numpy as np
        import torch
        positions = self._selection_positions()
        if positions is None or not hasattr(self.source, "_batch"):
            return {}
        limit = int(getattr(self.cfg, "checkpoint_eval_frames", 2048))
        picks = np.sort(np.asarray(positions, dtype=np.int64)[:limit])
        chunk = 256
        q_true, q_pred, ep_true, ep_prob, ep_mask = [], [], [], [], []
        groups: dict[str, list[int]] = {}
        offset = 0
        self.model.eval()
        with torch.no_grad():
            for start in range(0, picks.size, chunk):
                batch = self.source._batch(picks[start:start + chunk],
                                           split="selection").to(
                    self.device)
                out = self.model(batch.forward_view, qc=batch.qc)
                sup = batch.supervision
                q_true.append(sup["q_true"].detach().cpu().numpy())
                q_pred.append(out["q"].detach().cpu().numpy())
                logits = out["endpoint_logit"].detach().cpu().numpy()
                ep_prob.append(1.0 / (1.0 + np.exp(-logits)))
                ep_true.append(sup["y_endpoint"].detach().cpu().numpy())
                ep_mask.append(sup["endpoint_mask"].detach().cpu().numpy())
                for index, meta in enumerate(batch.frame_meta):
                    groups.setdefault(str(meta.get("group_key", "")),
                                      []).append(offset + index)
                offset += int(batch.n_graphs)
        self.model.train()
        if not q_true:
            return {}
        q_t = np.concatenate(q_true).astype(np.float64)
        q_p = np.concatenate(q_pred).astype(np.float64)
        p = np.concatenate(ep_prob).astype(np.float64)
        y = np.concatenate(ep_true).astype(np.float64)
        mask = np.concatenate(ep_mask).astype(bool)
        q_mae = float(np.abs(q_p - q_t).mean())
        brier = float(np.mean((p[mask] - y[mask]) ** 2))
        edges = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        if mask.any():
            idx = np.clip(np.digitize(p[mask], edges[1:-1]), 0, 9)
            for b in range(10):
                sel = idx == b
                if sel.any():
                    ece += sel.mean() * abs(float(p[mask][sel].mean()
                                                  - y[mask][sel].mean()))
        pair_total = pair_hits = 0
        for rows in groups.values():
            if len(rows) < 2:
                continue
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    gap = q_t[rows[j]] - q_t[rows[i]]
                    if abs(float(gap)) < 0.05:
                        continue
                    pair_total += 1
                    pair_hits += int(np.sign(q_p[rows[j]]
                                             - q_p[rows[i]]) == np.sign(gap))
        return {"q_mae": q_mae, "brier_clean": brier, "ece_clean": ece,
                "ordering_accuracy": (pair_hits / pair_total
                                       if pair_total else None),
                "n_frames": int(mask.size),
                "n_clean_endpoint": int(mask.sum()),
                "subset_sha256": str(getattr(self, "_selection_sha", ""))}

    def evaluate(self) -> dict:
        if str(getattr(self.cfg, "checkpoint_metric", "val_loss")) == \
                "brier_composite":
            metrics = self._selection_metrics()
            if metrics:
                q_mae = float(metrics["q_mae"])
                best_q = getattr(self, "_best_selection_q", None)
                if best_q is None:
                    best_q = q_mae
                allowed = float(best_q) * 1.01
                score = float(metrics["brier_clean"])
                if q_mae > allowed:
                    score += 10.0 * (q_mae - allowed) / max(best_q, 1e-9)
                metrics["selection_score"] = score
                metrics["val_loss"] = float(metrics["brier_clean"])
                return metrics
        self.model.eval()
        total, n_batches, n_skipped = 0.0, 0, 0
        with torch.no_grad():
            for batch in self.source.inner_val_batches(
                    max(int(self.cfg.batch_size) * 2, 8)):
                batch = batch.to(self.device)
                if not self._has_supervision(batch):
                    n_skipped += 1
                    continue
                out = self.model(batch.forward_view, qc=batch.qc)
                total += float(self._active_loss(out, batch).detach().cpu())
                n_batches += 1
        self.model.train()
        value = total / max(n_batches, 1)
        return {"val_loss": value if n_batches else float("nan"),
                "n_batches": n_batches, "n_skipped": n_skipped}

    def _checkpoint_dir(self) -> Path | None:
        if self.out_dir is None:
            return None
        path = self.out_dir / "checkpoints" / self.experiment_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_checkpoint(self, name: str, epoch: int | None = None) -> Path | None:
        path_dir = self._checkpoint_dir()
        if path_dir is None:
            return None
        path = path_dir / name
        payload = {
            "experiment_id": self.experiment_id,
            "kind": "dual_decoder",
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "absolute_update": int(self.absolute_update),
            "best_val_loss": float(self.best_val_loss),
            "config_hash": self.config_hash,
            "run_config": self.cfg.to_dict(),
            "weights_sha256": weights_sha256(self.model),
            "provenance": json_safe(self.provenance),
            "schedule": self._schedule_state(),
            "history": self.history,
            "lambda_rank_effective": float(self._lambda_rank_effective),
            "rank_probe": json_safe(self.rank_probe),
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path) -> dict:
        payload = torch.load(Path(path), map_location=self.device,
                             weights_only=False)
        if payload.get("kind") not in (None, "dual_decoder"):
            raise ValueError(
                f"checkpoint kind {payload.get('kind')!r} is not dual_decoder")
        self.model.load_state_dict(payload["model_state"])
        if payload.get("optimizer_state"):
            self.optimizer.load_state_dict(payload["optimizer_state"])
        self.absolute_update = int(payload.get("absolute_update",
                                               payload.get("epoch", 0)))
        self.best_val_loss = float(payload.get("best_val_loss", float("inf")))
        self.history = list(payload.get("history", []))
        if "lambda_rank_effective" in payload:
            self._lambda_rank_effective = float(
                payload["lambda_rank_effective"])
        if isinstance(payload.get("rank_probe"), dict):
            self.rank_probe = dict(payload["rank_probe"])
        self.state.global_step = int(self.absolute_update)
        self.state.epoch = int(self.absolute_update)
        self.state.history = self.history
        self.state.best_val_loss = self.best_val_loss
        return payload

    def _schedule_state(self) -> dict:
        hasher = getattr(self.source, "schedule", None)
        return {} if hasher is None else hasher.state_dict()

    def train(self) -> dict:
        t0 = time.time()
        self.model.train()
        self.state.started_at = utc_now()
        self._fire("on_train_begin")
        self._endpoint_weight(self.source.draw_train_batch(1))
        self.provenance["endpoint_pos_weight_mode"] = str(getattr(
            self.cfg, "endpoint_pos_weight", "auto"))
        self.provenance["endpoint_pos_weight"] = float(
            self._endpoint_pos_weight)
        stats_sha = str(getattr(self.model, "qc_gate_stats_sha256", ""))
        if stats_sha:
            self.provenance["qc_gate_stats_sha256"] = stats_sha
        start = self.absolute_update
        last_val = {"val_loss": float("nan")}
        for update in range(start + 1, int(self.cfg.max_updates) + 1):
            lr = _lr_at_update(update, warmup=int(self.cfg.warmup_updates),
                               peak=float(self.cfg.lr))
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            batch = self.source.draw_train_batch(update).to(self.device)
            if not self._has_supervision(batch):
                self.skipped_updates += 1
                self.absolute_update = update
                self._log(update, lr, None, skipped=True)
                continue
            out = self.model(batch.forward_view, qc=batch.qc)
            lambda_rank = self._lambda_rank_at(update)
            if self.cfg.track == "move":
                loss = self._move_loss(out, batch)
            else:
                parts = self._process_parts(out, batch, lambda_rank=lambda_rank)
                loss = parts["loss"]
                if self._in_rank_probe_window(update):
                    self._observe_rank_probe(update, parts)
                    self.rank_probe["status"] = "IN_PROGRESS"
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite dual-decoder loss at update {update}")
            self._backward(loss)
            self._optimizer_step()
            self.absolute_update = update
            self.state.epoch = int(update)
            self.state.global_step = int(update)
            self.state.epoch_step = int(update)
            self.state.train_loss = float(loss.detach().cpu())
            self.state.elapsed_s = time.time() - t0
            self.state.extra["lr"] = float(lr)
            self._fire("on_batch_end")
            self._log(update, lr, float(loss.detach().cpu()))
            if (self._rank_warmup is not None
                    and update == int(self._rank_warmup)
                    + self._rank_probe_updates
                    and self.rank_probe.get("status") in (
                        "PENDING", "IN_PROGRESS")):
                self._finalize_rank_probe(update)
            if update % max(int(self.cfg.val_every), 1) == 0 \
                    or update == int(self.cfg.max_updates):
                last_val = self.evaluate()
                record = {"update": int(update), "train_loss":
                          float(loss.detach().cpu()), **last_val}
                self.history.append(record)
                improved = (float(last_val.get("val_loss", float("nan")))
                            < self.best_val_loss - 1e-8)
                if "selection_score" in last_val:
                    improved = float(last_val["selection_score"]) < \
                        self.best_val_loss - 1e-9
                    if improved:
                        self.best_val_loss = float(
                            last_val["selection_score"])
                        self._best_selection_q = float(last_val["q_mae"])
                self.state.val_loss = float(
                    last_val.get("val_loss", float("nan")))
                self.state.best_val_loss = self.best_val_loss
                self.state.improved = bool(improved)
                self.state.epoch_seconds = 0.0
                self.state.metrics = dict(last_val)
                self.state.extra["selection"] = dict(last_val)
                self.state.history = self.history
                self._fire("on_epoch_end")
                if improved and not self._has_checkpoint_callback:
                    self.save_checkpoint("best.pt", int(update))
                if bool(self.state.should_stop):
                    break
            if update % max(int(self.cfg.checkpoint_every), 1) == 0 \
                    or update == int(self.cfg.max_updates):
                self.save_checkpoint("last.pt")
        if (self._rank_warmup is not None
                and self.rank_probe.get("status") in (
                    "PENDING", "IN_PROGRESS")):
            self._finalize_rank_probe(int(self.absolute_update))
        self.save_checkpoint("last.pt", int(self.absolute_update))
        self.state.history = self.history
        self.state.metrics["train_seconds"] = round(time.time() - t0, 3)
        self.state.elapsed_s = time.time() - t0
        self._fire("on_train_end")
        elapsed = time.time() - t0
        return {
            "kind": "dual_decoder", "track": self.cfg.track,
            "decoder": self.cfg.decoder, "qc_schema": self.cfg.qc_schema,
            "qc_groups": list(self.cfg.qc_groups),
            "absolute_update": int(self.absolute_update),
            "max_updates": int(self.cfg.max_updates),
            "skipped_updates": int(self.skipped_updates),
            "best_val_loss": self.best_val_loss,
            "history": self.history, "val": last_val,
            "train_seconds": round(elapsed, 3), "device": str(self.device),
            "lr": float(self.cfg.lr), "warmup_updates": int(self.cfg.warmup_updates),
            "val_every": int(self.cfg.val_every),
            "checkpoint_every": int(self.cfg.checkpoint_every),
            "optimizer": self.cfg.optimizer,
            "param_report": json_safe(
                getattr(self.model, "param_report", lambda: {})()),
            "checkpoint_origin": getattr(self.model, "checkpoint_origin", ""),
            "decoder_origins": json_safe(
                getattr(self.model, "decoder_origins", {})),
            "config_hash": self.config_hash,
            "endpoint_pos_weight": float(self._endpoint_pos_weight),
            "endpoint_pos_weight_mode": str(getattr(
                self.cfg, "endpoint_pos_weight", "auto")),
            "lambda_rank_base": float(self._lambda_rank_base),
            "lambda_rank_effective": float(self._lambda_rank_effective),
            "rank_warmup_updates": (None if self._rank_warmup is None
                                    else int(self._rank_warmup)),
            "rank_probe": json_safe(self.rank_probe),
            "selection": dict(self.state.extra.get("selection", {})),
        }

    def _backward(self, loss: torch.Tensor) -> None:
        loss.backward()

    def _optimizer_step(self) -> None:
        if self.cfg.grad_clip:
            nn.utils.clip_grad_norm_(self.model.parameters(),
                                     float(self.cfg.grad_clip))
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _log(self, update: int, lr: float, loss: float | None, *,
             skipped: bool = False) -> None:
        if self._log_path is None:
            return
        row = {"update": int(update), "lr": float(lr), "loss": loss,
               "skipped": bool(skipped), "absolute_update": int(update)}
        if self._rank_warmup is not None:
            row["lambda_rank_effective"] = float(self._lambda_rank_effective)
            row["rank_active"] = bool(
                int(update) > int(self._rank_warmup) + self._rank_probe_updates)
        with self._log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(json_safe(row), ensure_ascii=False) + "\n")

def _key_ptr_from_batch(forward_view: dict) -> torch.Tensor:
    key_index = forward_view["key_index"].long()
    graph_index = forward_view["graph_index"].long()
    n_graphs = int(forward_view["cv_target_delta"].shape[0])
    device = key_index.device
    counts = torch.zeros(n_graphs, dtype=torch.long, device=device)
    if int(key_index.numel()):
        counts.index_add_(0, graph_index[key_index], torch.ones(
            int(key_index.numel()), dtype=torch.long, device=device))
    ptr = torch.zeros(n_graphs + 1, dtype=torch.long, device=device)
    if n_graphs:
        ptr[1:] = torch.cumsum(counts, dim=0)
    return ptr

def preflight_dual_decoder(model, batch, *, device: str = "cpu",
                           grad_clip: float = 1.0,
                           track: str = "move") -> dict:
    from pes2ts_v5.losses.dual_decoder import (
        LAMBDA_COS,
        build_order_pairs,
        move_frame_mask,
        move_track_loss,
        process_track_loss,
    )

    model.to(device)
    model.train()
    batch = batch.to(device)
    out = model(batch.forward_view, qc=batch.qc)
    supervision = batch.supervision
    if track == "move":
        parts = move_track_loss(
            out, y_teacher=supervision["y_teacher"],
            degK=batch.forward_view["degK"][
                batch.forward_view["key_index"].long()],
            key_ptr=_key_ptr_from_batch(batch.forward_view),
            pos=batch.forward_view["pos"],
            key_index=batch.forward_view["key_index"],
            pair_index=supervision["pair_index"],
            frame_mask=move_frame_mask(batch.label_status),
            frame_weight=supervision["frame_weight"],
            lambda_cos=LAMBDA_COS)
    else:
        parts = process_track_loss(
            out, q_true=supervision["q_true"], q_mask=supervision["q_mask"],
            order_pairs=build_order_pairs(supervision, batch.curve_ids),
            y_endpoint=supervision["y_endpoint"],
            endpoint_mask=supervision["endpoint_mask"],
            endpoint_pos_weight=1.0,
            frame_weight=supervision["frame_weight"])
    loss = parts["loss"]
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite dual-decoder preflight: {float(loss)}")
    loss.backward()
    if grad_clip:
        nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    n_grad, grads_finite = 0, True
    for param in model.parameters():
        if param.grad is None:
            continue
        n_grad += 1
        if not bool(torch.isfinite(param.grad).all().item()):
            grads_finite = False
    return {"loss": float(loss.detach().cpu()), "loss_finite": True,
            "grads_finite": bool(grads_finite), "n_grad_params": int(n_grad),
            "track": str(track), "device": str(device)}

class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:
        return False

def preflight_forward_backward(
    model: torch.nn.Module,
    batch: dict,
    *,
    loss_fn: nn.Module | None = None,
    loss_weights: dict | None = None,
    device: str = "cpu",
    grad_clip: float = 1.0,
) -> dict:
    model.to(device)
    model.train()
    moved = {key: (value.to(device) if torch.is_tensor(value) else value)
             for key, value in batch.items()}
    out = model(moved)
    parts = (loss_fn(out, moved) if loss_fn is not None
             else model.losses(out, moved, loss_weights))
    loss = parts["total"]
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite preflight loss: {float(loss)}")
    loss.backward()
    if grad_clip:
        nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
    n_grad = 0
    grads_finite = True
    for param in model.parameters():
        if param.grad is None:
            continue
        n_grad += 1
        if not bool(torch.isfinite(param.grad).all().item()):
            grads_finite = False
    return {
        "loss": float(loss.detach().cpu()),
        "loss_finite": True,
        "grads_finite": bool(grads_finite),
        "n_grad_params": int(n_grad),
        "device": str(device),
    }
