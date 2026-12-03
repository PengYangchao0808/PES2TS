"""Runner helpers for the V6.1 dual-decoder path (single engine, no CLI).

These functions are called from :mod:`pes2ts_v5.runner` — the CLI entry point
stays single.  They only assemble the data source / model / trainer and call
``DualDecoderTrainer`` (the unique backward/step site), so no training loop is
duplicated.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pes2ts_v5.configs.schema import ExperimentConfig, config_hash, config_to_dict
from pes2ts_v5.data.resolve import resolve_dual_decoder_source
from pes2ts_v5.evaluation.single_step import evaluate_dual_decoder
from pes2ts_v5.models.registry import build_model_from_config
from pes2ts_v5.training._util import (
    json_safe,
    param_count,
    resolve_device,
    set_seed,
    write_json,
)
from pes2ts_v5.training.callbacks import build_callbacks
from pes2ts_v5.training.trainer import (
    DualDecoderTrainConfig,
    DualDecoderTrainer,
    preflight_dual_decoder,
)

DUAL_DECODER_EVAL_SPLITS = ("valid",)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_resolved(cfg: ExperimentConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config_to_dict(cfg), ensure_ascii=False,
                               indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def run_dual_decoder_train(cfg: ExperimentConfig, *, run_dir: Path,
                           config_path: Path | None = None,
                           device: str | None = None,
                           max_updates: int | None = None,
                           resume: str | Path | None = None) -> dict:
    """Train one dual-decoder track through the shared trainer path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = config_hash(cfg)
    set_seed(int(cfg.seed))
    _write_resolved(cfg, run_dir / "config_resolved.json")
    source, data_info = resolve_dual_decoder_source(cfg)
    model = build_model_from_config(
        cfg.model, seed=int(cfg.seed),
        frame_feat_dim=int(getattr(source, "frame_feat_dim", 0) or 0),
        static_feat_dim=int(getattr(source, "static_feat_dim", 0) or 0))
    train_cfg = DualDecoderTrainConfig.from_experiment(
        cfg, max_updates=max_updates)
    if device is not None:
        train_cfg.device = str(device)
    callback_names = [name for name in cfg.training.callbacks
                      if name not in ("log",)]  # per-update log is internal
    callbacks = build_callbacks(
        callback_names, out_dir=run_dir, patience=int(cfg.training.patience),
        repo_root=REPO_ROOT)
    trainer = DualDecoderTrainer(
        model, source, train_cfg, out_dir=run_dir, callbacks=callbacks,
        experiment_id=cfg.experiment_id, config_hash=cfg_hash,
        provenance={
            "schema": "pes2ts_v6_dual_decoder_run_v1",
            "kind": "dual_decoder",
            "track": cfg.model.track,
            "decoder": cfg.model.decoder,
            "qc_schema": cfg.model.qc_schema,
            "qc_groups": list(cfg.model.qc_groups),
            "config_path": None if config_path is None else str(config_path),
            "data": data_info,
            "checkpoint_origin": getattr(model, "checkpoint_origin", ""),
            "decoder_origins": getattr(model, "decoder_origins", {}),
        })
    if resume is not None:
        trainer.load_checkpoint(resume)
    report = trainer.train()

    evaluation: dict[str, Any] = {}
    for split in cfg.evaluation.splits:
        evaluation[split] = evaluate_dual_decoder(
            model, source, split, profile=str(cfg.model.track),
            device=str(trainer.device),
            max_batches=int(cfg.training.batch_size))
    for split in cfg.evaluation.ood:
        evaluation[split] = evaluate_dual_decoder(
            model, source, split, profile=str(cfg.model.track),
            device=str(trainer.device))
    summary = {
        "status": "ok", "mode": "train", "kind": "dual_decoder",
        "experiment_id": cfg.experiment_id, "config_hash": cfg_hash,
        "run_dir": str(run_dir), "device": str(trainer.device),
        "data": data_info,
        "model": {
            "kind": "dual_decoder", "track": cfg.model.track,
            "decoder": cfg.model.decoder, "qc_schema": cfg.model.qc_schema,
            "qc_groups": list(cfg.model.qc_groups),
            "total_params": param_count(model),
            "param_report": json_safe(model.param_report()),
            "checkpoint_origin": getattr(model, "checkpoint_origin", ""),
            "decoder_origins": json_safe(
                getattr(model, "decoder_origins", {})),
        },
        "training": json_safe(report),
        "evaluation": json_safe(evaluation),
        "checkpoints": _checkpoints(trainer, run_dir),
        "artifacts": {
            "config_resolved": str(run_dir / "config_resolved.json"),
            "summary": str(run_dir / "summary.json"),
            "train_log": str(run_dir / "train_log.jsonl"),
        },
    }
    write_json(run_dir / "summary.json", summary)
    return summary


def _checkpoints(trainer: DualDecoderTrainer, run_dir: Path) -> dict[str, str]:
    path_dir = trainer._checkpoint_dir()
    if path_dir is None:
        return {}
    return {p.name: str(p) for p in sorted(path_dir.glob("*.pt"))}


def run_dual_decoder_eval(cfg: ExperimentConfig, run_dir: Path, *,
                          device: str | None = None) -> dict:
    """Evaluate a finished dual-decoder run directory (writes ``eval.json``)."""
    from pes2ts_v5.models.dual_decoder.model import (
        load_dual_decoder_from_checkpoint,
    )

    checkpoint = _find_checkpoint(run_dir)
    if checkpoint is None:
        raise FileNotFoundError(f"no *.pt checkpoint under {run_dir}")
    model = load_dual_decoder_from_checkpoint(
        checkpoint, seed=int(cfg.seed), active_track=str(cfg.model.track),
        qc_schema=str(cfg.model.qc_schema),
        qc_groups=tuple(cfg.model.qc_groups))
    source, data_info = resolve_dual_decoder_source(cfg)
    resolved = resolve_device(device or cfg.training.device)
    results: dict[str, Any] = {}
    for split in list(cfg.evaluation.splits) + list(cfg.evaluation.ood):
        results[split] = evaluate_dual_decoder(
            model, source, split, profile=str(cfg.model.track),
            device=str(resolved))
    summary = {
        "status": "ok", "mode": "eval", "kind": "dual_decoder",
        "experiment_id": cfg.experiment_id, "config_hash": config_hash(cfg),
        "run_dir": str(run_dir), "checkpoint": str(checkpoint),
        "device": str(resolved), "data": data_info,
        "evaluation": json_safe(results),
    }
    write_json(run_dir / "eval.json", summary)
    return summary


def _find_checkpoint(run_dir: Path) -> Path | None:
    candidates = sorted((run_dir / "checkpoints").glob("*/*.pt"))
    for name in ("best.pt", "last.pt"):
        for path in candidates:
            if path.name == name:
                return path
    return candidates[0] if candidates else None


def run_dual_decoder_smoke(cfg: ExperimentConfig, *,
                           device: str | None = None) -> dict:
    """Build source+model and run one finite forward/backward per active track."""
    set_seed(int(cfg.seed))
    source, data_info = resolve_dual_decoder_source(cfg)
    model = build_model_from_config(cfg.model, seed=int(cfg.seed))
    resolved = resolve_device(device or cfg.training.device)
    batch = source.draw_train_batch(1)
    preflight = preflight_dual_decoder(
        model, batch, device=str(resolved), track=str(cfg.model.track))
    return {
        "status": "ok", "mode": "smoke", "kind": "dual_decoder",
        "experiment_id": cfg.experiment_id, "config_hash": config_hash(cfg),
        "device": str(resolved), "data": data_info,
        "model": {
            "track": cfg.model.track, "decoder": cfg.model.decoder,
            "qc_schema": cfg.model.qc_schema,
            "qc_groups": list(cfg.model.qc_groups),
            "total_params": param_count(model),
            "param_report": json_safe(model.param_report()),
            "checkpoint_origin": getattr(model, "checkpoint_origin", ""),
        },
        "preflight": preflight,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


__all__ = [
    "DUAL_DECODER_EVAL_SPLITS", "run_dual_decoder_eval",
    "run_dual_decoder_smoke", "run_dual_decoder_train",
]
