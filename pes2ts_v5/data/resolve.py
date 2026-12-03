
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from pes2ts_v5.configs.schema import SYNTHETIC_SPLIT_POLICIES, ExperimentConfig
from pes2ts_v5.data.contracts import IDX_V2_PREFIX, DataSourceUnreachable
from pes2ts_v5.data.manifest import V55ContractNotAvailable
from pes2ts_v5.data.trajectories import V5TrajectoryDataset, build_synthetic_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_KEYS = (
    "frame_feats", "delta_s", "frame_mask", "move_target", "move_mask",
    "process_label", "process_mask", "process_progress", "progress_mask",
    "trust_label", "trust_mask", "q", "s",
)
SOURCE_STORE = "store_manifest"
SOURCE_SYNTHETIC = "synthetic_fixture"
SOURCE_IDX_V2 = "idx_v2"

class DataDimensionMismatch(RuntimeError):

    code = "DATA_DIM_MISMATCH"

def resolve_repo_path(path: str | Path) -> Path:
    target = Path(path)
    return target if target.is_absolute() else (REPO_ROOT / target)

def parse_store_spec(store_manifest: str) -> tuple[str, str]:
    text = str(store_manifest).strip()
    lowered = text.lower()
    if lowered.startswith(IDX_V2_PREFIX):
        return SOURCE_IDX_V2, text[len(IDX_V2_PREFIX):].strip()
    return SOURCE_STORE, text

def _truncate_batch(batch: dict, max_frames: int) -> dict:
    out = dict(batch)
    for key in SEQUENCE_KEYS:
        value = out.get(key)
        if torch.is_tensor(value) and value.dim() >= 2:
            out[key] = value[:, :max_frames]
    lengths = out.get("lengths")
    if torch.is_tensor(lengths):
        out["lengths"] = lengths.clamp(max=int(max_frames))
    return out

class CappedDataset:

    def __init__(self, dataset, *, limit: int | None = None,
                 max_frames: int | None = None):
        self._dataset = dataset
        self.limit = None if limit is None else int(limit)
        self.max_frames = None if max_frames is None else int(max_frames)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def _capped_fraction(self, split: str, fraction: float) -> float:
        if self.limit is None:
            return float(fraction)
        n_reactions = len(self._dataset.reaction_ids_for_split(split))
        if n_reactions == 0:
            return float(fraction)
        return min(float(fraction), self.limit / n_reactions)

    def iter_batches(self, split: str, **kwargs: Any):
        kwargs = dict(kwargs)
        kwargs["fraction"] = self._capped_fraction(split, kwargs.get("fraction", 1.0))
        for batch, meta in self._dataset.iter_batches(split, **kwargs):
            if self.max_frames is not None:
                batch = _truncate_batch(batch, self.max_frames)
            yield batch, meta

def _check_declared_dims(cfg: ExperimentConfig, dataset: Any) -> dict[str, int]:
    dims = {
        "frame_feat_dim": int(dataset.frame_feat_dim),
        "static_feat_dim": int(dataset.static_feat_dim),
        "q_dim": int(dataset.q_dim),
    }
    declared = {
        "frame_feat_dim": cfg.data.frame_feat_dim,
        "static_feat_dim": cfg.data.static_feat_dim,
    }
    for key, value in declared.items():
        if value is not None and int(value) != dims[key]:
            raise DataDimensionMismatch(
                f"data.{key}={value} declared in the config but the dataset at "
                f"{cfg.data.store_manifest!r} reports {dims[key]}; fix the explicit "
                "override (it is never used as a magic model default)")
    return dims

def _resolve_idx_v2(cfg: ExperimentConfig, path: str) -> tuple[Any, dict]:
    root = resolve_repo_path(path)
    info: dict[str, Any] = {
        "store_manifest": str(cfg.data.store_manifest),
        "split_policy": cfg.data.split_policy,
        "source": SOURCE_IDX_V2,
        "idx_v2_root": str(root),
    }
    if not str(path):
        raise DataSourceUnreachable(
            "data.store_manifest uses the 'idx_v2:' prefix but has no path")
    if not root.exists():
        raise DataSourceUnreachable(
            f"idx_v2 source {root} does not exist on this host; set "
            "data.store_manifest to an existing idx_v2 directory (or use the "
            "synthetic fixture policy). No data is fabricated.")
    if not (root / "curves.json").exists():
        raise DataSourceUnreachable(
            f"idx_v2 source {root} has no curves.json; not a readable v53mp_idx_v2 "
            "index directory")
    from pes2ts_v5.data.idx_v2_source import (
        IdxV2SequenceDataset,
        load_idx_v2_reader,
        load_idx_v2_view,
    )

    reader = load_idx_v2_reader(root)  # DataContractUnavailable if readers absent
    view = load_idx_v2_view(reader, seed=int(cfg.seed),
                            max_curves=_idx_v2_max_curves(cfg))
    dataset = IdxV2SequenceDataset(view)
    info["dataset_hash"] = str(dataset.dataset_hash)
    info["dataset_version"] = str(dataset.dataset_version)
    info["counts"] = dict(dataset.counts)
    info["split_counts"] = dataset.split_counts()
    info["contract_backend"] = str(dataset.contract_backend)
    try:
        info["idx_v2_manifest"] = reader.manifest_doc()
    except Exception:  # optional provenance detail; not a source failure
        info["idx_v2_manifest"] = {"note": "reader.manifest_doc() unavailable"}
    return dataset, info

def _idx_v2_max_curves(cfg: ExperimentConfig) -> dict[str, int] | None:
    if cfg.data.limit is None:
        return None
    limit = int(cfg.data.limit)
    return {"train": limit, "valid": limit, "id": limit}

def resolve_dataset(cfg: ExperimentConfig) -> tuple[Any, dict]:
    kind, path = parse_store_spec(cfg.data.store_manifest)
    if kind == SOURCE_IDX_V2:
        dataset, info = _resolve_idx_v2(cfg, path)
        if cfg.data.max_frames is not None:
            info["caps"] = {"max_frames": cfg.data.max_frames}
            dataset = CappedDataset(dataset, max_frames=cfg.data.max_frames)
        info["dims"] = _check_declared_dims(cfg, dataset)
        return dataset, info

    store = resolve_repo_path(path)
    info: dict[str, Any] = {
        "store_manifest": str(store),
        "split_policy": cfg.data.split_policy,
    }
    if (store / "manifest.json").exists():
        dataset = V5TrajectoryDataset(store)
        info["source"] = SOURCE_STORE
    elif cfg.is_synthetic():
        build_synthetic_dataset(store, seed=int(cfg.seed))
        dataset = V5TrajectoryDataset(store)
        info["source"] = SOURCE_SYNTHETIC
        info["note"] = ("no store manifest at store_manifest; built the "
                        "deterministic synthetic fixture there (synthetic split "
                        "policy)")
    else:
        raise V55ContractNotAvailable(
            f"no dataset manifest at {store} and split_policy="
            f"{cfg.data.split_policy!r} is not one of "
            f"{list(SYNTHETIC_SPLIT_POLICIES)}; refusing to fabricate data — "
            "build the V5.5 store or use a synthetic policy explicitly")
    if cfg.data.limit is not None or cfg.data.max_frames is not None:
        info["caps"] = {"limit": cfg.data.limit, "max_frames": cfg.data.max_frames}
        dataset = CappedDataset(dataset, limit=cfg.data.limit,
                                max_frames=cfg.data.max_frames)
    info["dims"] = _check_declared_dims(cfg, dataset)
    return dataset, info

def resolve_dual_decoder_source(cfg: ExperimentConfig) -> tuple[Any, dict]:
    from pes2ts_v5.data.dual_decoder_batches import (
        CohortGraphSource,
        FrameArrays,
        SyntheticDualDecoderSource,
    )

    provider = str(cfg.data.graph_provider).lower()
    qc_groups = tuple(cfg.model.qc_groups)
    info: dict[str, Any] = {
        "store_manifest": str(cfg.data.store_manifest),
        "split_policy": cfg.data.split_policy,
        "graph_provider": provider,
        "qc_schema": cfg.model.qc_schema,
        "qc_groups": list(qc_groups),
    }
    if provider == "synthetic":
        source = SyntheticDualDecoderSource(
            seed=int(cfg.seed),
            batch_graphs=int(cfg.training.batch_size),
            inner_val_graphs=max(4, int(cfg.training.batch_size)),
            qc_groups=qc_groups,
            with_qc=cfg.model.qc_schema == "eg11")
        info.update(source.identity())
        info["source"] = "synthetic_dual_decoder"
        return source, info

    manifest_path = cfg.data.cohort_manifest
    if not manifest_path:
        raise DataSourceUnreachable(
            "data.graph_provider='cohort' requires data.cohort_manifest")
    path = resolve_repo_path(str(manifest_path))
    if not path.is_file():
        raise DataSourceUnreachable(
            f"paired-cohort manifest {path} does not exist on this host; the "
            "V6.1 real-data assets were deleted 2026-11-23 and must be restored "
            "before a cohort run. No data is fabricated.")
    import json

    doc = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and doc.get("schema") == "v61_a0_forward_cohort_v1":

        teacher_manifest = getattr(cfg.data, "teacher_manifest", None)
        is_move = str(getattr(cfg.model, "track", "")).lower() == "move"
        if str(getattr(cfg.model, "qc_schema", "none")) != "none" and \
                tuple(getattr(cfg.model, "qc_groups", ()) or ()):
            from pes2ts_v5.data.a0_qc_source import A0QCShardCohortSource

            source = A0QCShardCohortSource(
                path, qc_feature_manifest=cfg.data.qc_feature_manifest,
                qc_groups=tuple(cfg.model.qc_groups),
                qc_schema=str(cfg.model.qc_schema),
                qc_seed=int(cfg.seed),
                qc_energy_reference=str(getattr(cfg.model, "qc_energy_reference", "x0")),
                teacher_dir=teacher_manifest if is_move else None,
                batch_graphs=max(2, int(cfg.training.batch_size)))
        elif is_move and teacher_manifest:
            from pes2ts_v5.data.a0_teacher_source import A0TeacherSource

            source = A0TeacherSource(
                path, teacher_dir=teacher_manifest,
                batch_graphs=max(2, int(cfg.training.batch_size)))
        else:
            from pes2ts_v5.data.a0_supervision_source import (
                A0CorrectedSupervisionSource,
            )

            source = A0CorrectedSupervisionSource(
                path, batch_graphs=max(2, int(cfg.training.batch_size)))
        for name in ("batch_sampling", "curves_per_batch", "frames_per_curve"):
            value = getattr(cfg.training, name, None)
            if value is not None and hasattr(source, name):
                setattr(source, name, value)
        info.update(source.identity())
        info["source"] = "a0_shard_cohort"
        info["cohort_manifest"] = str(path)
        return source, info
    records = doc.get("records") if isinstance(doc, dict) else None
    if not isinstance(records, list) or not records:
        raise DataSourceUnreachable(
            f"cohort manifest {path} has no non-empty 'records' list")

    def _frame(record: dict[str, Any]) -> FrameArrays:
        import numpy as np

        array_file = Path(str(record["array_file"]))
        if not array_file.is_absolute():
            array_file = path.parent / array_file
        with np.load(str(array_file), allow_pickle=False) as payload:
            forward = {str(k): payload[str(k)] for k in payload.files
                       if str(k) in _FORWARD_KEYS}
            supervision = {k: payload[k] for k in
                           ("y_teacher", "pair_index", "pair_edit",
                            "frame_weight", "q_true", "q_mask",
                            "y_endpoint", "endpoint_mask")
                           if k in payload.files}
            qc = None
            if cfg.model.qc_schema == "eg11":
                qc = {k: payload[k] for k in _QC_KEYS if k in payload.files}
                qc.setdefault("qc_schema", "eg11")
                qc.setdefault("qc_groups", qc_groups)
        return FrameArrays(
            position=int(record["position"]), curve_id=str(record["curve_id"]),
            direction=str(record.get("direction", "forward")),
            label_status=str(record.get("label_status", "ok")),
            forward_view=forward, supervision=supervision, qc=qc,
            sample_id=str(record.get("sample_id", record["position"])),
            stratum=str(record.get("stratum", "")),
            intent_class=str(record.get("intent_class", "")),
            split=str(record.get("split", "")))

    source = CohortGraphSource(
        records=records, frame_provider=_frame, seed=int(cfg.seed),
        train_positions=list(doc.get("train_positions", ())),
        inner_val_positions=list(doc.get("inner_val_positions", ())),
        qc_schema=str(cfg.model.qc_schema), qc_groups=qc_groups,
        manifest_sha256=str(doc.get("manifest_sha256", "")))
    info.update(source.identity())
    info["source"] = "cohort"
    info["cohort_manifest"] = str(path)
    info["qc_feature_manifest"] = cfg.data.qc_feature_manifest
    return source, info

_FORWARD_KEYS = (
    "z", "pos", "graph_index", "key_index", "is_key", "degK", "intent_role",
    "edge_index", "edge_attr", "b_src", "b_tgt", "delta_b_intent", "abs_delta",
    "is_changed", "cv_target_delta", "signed_intent")
_QC_KEYS = ("move_qc", "move_mask", "process_graph_qc", "process_graph_mask",
            "process_pair_qc", "process_pair_mask")

__all__ = [
    "CappedDataset", "DataDimensionMismatch", "REPO_ROOT", "SEQUENCE_KEYS",
    "SOURCE_IDX_V2", "SOURCE_STORE", "SOURCE_SYNTHETIC", "parse_store_spec",
    "resolve_dataset", "resolve_dual_decoder_source", "resolve_repo_path",
]
