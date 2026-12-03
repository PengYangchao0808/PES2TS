"""Single-step evaluation (V5.7-B T1): Move / Process / Trust metrics on a split.

This is the primary *offline prediction* metric set; it is explicitly **not** a
QC success or rollout-success metric.
"""

from __future__ import annotations

import numpy as np
import torch

from pes2ts_v5.evaluation._common import (
    binary_auc,
    masked_cosine,
    masked_rmse,
    to_device,
)


def _empty_metrics() -> dict:
    return {
        "n_batches": 0, "n_frames": 0, "n_move": 0, "n_process": 0,
        "n_progress": 0, "n_trust": 0,
        "move_rmse": float("nan"), "move_cosine": float("nan"),
        "process_acc": float("nan"), "process_auc": float("nan"),
        "progress_mae": float("nan"), "trust_auc": float("nan"),
        "mask_coverage": {},
    }


@torch.no_grad()
def evaluate_model_batches(
    model,
    batches,
    *,
    device="cpu",
) -> dict:
    """Accumulate single-step metrics over an iterator of ``(batch, meta)``."""
    model.eval()
    move_pred, move_tgt, move_mask = [], [], []
    proc_pred, proc_tgt, proc_mask = [], [], []
    prog_pred, prog_tgt, prog_mask = [], [], []
    trust_pred, trust_tgt, trust_mask = [], [], []
    n_frames = 0
    n_batches = 0
    for batch, _meta in batches:
        batch = to_device(batch, device)
        out = model(batch)
        valid = batch["frame_mask"]
        n_frames += int(valid.sum().item())
        n_batches += 1
        m = batch["move_mask"] & valid
        if m.any():
            move_pred.append(out["move"][m].cpu())
            move_tgt.append(batch["move_target"][m].cpu())
            move_mask.append(torch.ones(int(m.sum().item()), dtype=torch.bool))
        pm = batch["process_mask"] & valid
        if pm.any():
            proc_pred.append(torch.softmax(out["process_logits"], dim=-1)[pm].cpu())
            proc_tgt.append(batch["process_label"][pm].cpu())
            proc_mask.append(torch.ones(int(pm.sum().item()), dtype=torch.bool))
        gm = batch["progress_mask"] & valid
        if gm.any():
            prog_pred.append(out["process_progress"][gm].cpu())
            prog_tgt.append(batch["process_progress"][gm].cpu())
            prog_mask.append(torch.ones(int(gm.sum().item()), dtype=torch.bool))
        tm = batch["trust_mask"] & valid
        if tm.any():
            trust_pred.append(torch.sigmoid(out["trust_logit"])[tm].cpu())
            trust_tgt.append(batch["trust_label"][tm].cpu())
            trust_mask.append(torch.ones(int(tm.sum().item()), dtype=torch.bool))
    metrics = _empty_metrics()
    metrics["n_batches"] = n_batches
    metrics["n_frames"] = n_frames
    if move_pred:
        pred = torch.cat(move_pred)
        tgt = torch.cat(move_tgt)
        mask = torch.cat(move_mask)
        metrics["n_move"] = int(mask.numel())
        metrics["move_rmse"] = masked_rmse(pred, tgt, mask)
        metrics["move_cosine"] = masked_cosine(pred, tgt, mask)
    if proc_pred:
        prob = torch.cat(proc_pred)
        tgt = torch.cat(proc_tgt).numpy()
        metrics["n_process"] = int(tgt.shape[0])
        metrics["process_acc"] = float((prob.argmax(dim=-1).numpy() == tgt).mean())
        near = prob[:, 1].numpy()
        metrics["process_auc"] = binary_auc(near, (tgt == 1).astype(np.float64))
    if prog_pred:
        pred = torch.cat(prog_pred)
        tgt = torch.cat(prog_tgt)
        mask = torch.cat(prog_mask)
        metrics["n_progress"] = int(mask.numel())
        metrics["progress_mae"] = float(((pred - tgt).abs() * mask).sum().item()
                                        / max(int(mask.sum().item()), 1))
    if trust_pred:
        pred = torch.cat(trust_pred).numpy()
        tgt = torch.cat(trust_tgt).numpy()
        metrics["n_trust"] = int(tgt.shape[0])
        metrics["trust_auc"] = binary_auc(pred, (tgt >= 0.5).astype(np.float64))
    metrics["mask_coverage"] = {
        "move": metrics["n_move"] / max(n_frames, 1),
        "process": metrics["n_process"] / max(n_frames, 1),
        "trust": metrics["n_trust"] / max(n_frames, 1),
    }
    return metrics


def evaluate_single_step(
    model,
    dataset,
    split: str = "id",
    *,
    device="cpu",
    batch_size: int = 8,
    max_batches: int | None = None,
    fraction: float = 1.0,
    seed: int = 17,
) -> dict:
    batches = dataset.iter_batches(
        split, batch_size=batch_size, shuffle=False, seed=seed,
        fraction=fraction, max_batches=max_batches)
    metrics = evaluate_model_batches(model, batches, device=device)
    metrics["split"] = split
    return metrics


#: Splits the dual-decoder profile can actually evaluate.
DUAL_DECODER_SPLITS: dict[str, str] = {
    "valid": "inner_val", "inner_val": "inner_val"}


def evaluate_dual_decoder(
    model,
    source,
    split: str = "valid",
    *,
    profile: str = "move",
    device="cpu",
    tau_end: float | None = None,
    max_batches: int | None = None,
) -> dict:
    """Evaluate one dual-decoder track profile on an available split.

    Unknown / unavailable splits are returned as a TYPED status
    (``split_unavailable``) and are never silently mapped onto ``valid``/``id``
    (the old ``evaluate_ood`` default must not leak into frozen evaluation).
    """
    from pes2ts_v5.evaluation.dual_decoder import evaluate_frames
    from pes2ts_v5.losses.dual_decoder import global_pair_rows_to_slots

    if split not in DUAL_DECODER_SPLITS:
        return {
            "status": "split_unavailable", "code": "SPLIT_UNAVAILABLE",
            "split": str(split), "profile": str(profile),
            "note": ("the dual-decoder profile has no batch source for this "
                     "split; it is reported, never defaulted to id/valid")}
    batches = list(source.inner_val_batches(max(8, int(max_batches or 8))))
    if max_batches is not None:
        batches = batches[: int(max_batches)]
    if not batches:
        return {"status": "split_unavailable", "code": "SPLIT_EMPTY",
                "split": str(split), "profile": str(profile)}
    frames = []
    model.eval()
    with torch.no_grad():
        for batch in batches:
            batch = batch.to(device)
            out = model(batch.forward_view, qc=batch.qc)
            frames.extend(_frames_from_batch(out, batch, global_pair_rows_to_slots))
    report = evaluate_frames(frames, tau_end=tau_end)
    report["status"] = "ok"
    report["profile"] = str(profile)
    report["split"] = str(split)
    report["track"] = str(getattr(model, "active_track", profile))
    return report


def _frames_from_batch(out, batch, pair_to_slots) -> list:
    """Per-graph :class:`EvalFrame` rows from one collated graph batch."""
    from pes2ts_v5.evaluation.dual_decoder import EvalFrame

    forward = batch.forward_view
    key_index = forward["key_index"].long()
    graph_index = forward["graph_index"].long()
    graph_of_key = graph_index[key_index]
    pos = forward["pos"]
    pair_index = batch.supervision["pair_index"].long()
    slots = pair_to_slots(pair_index, key_index, int(pos.shape[0]))
    pair_graph = graph_of_key[slots[0]] if int(slots.numel()) else torch.zeros(
        0, dtype=torch.long)
    n_graphs = int(forward["cv_target_delta"].shape[0])
    y = batch.supervision["y_teacher"].to(device=pos.device)
    frames = []
    for g in range(n_graphs):
        key_rows = torch.nonzero(graph_of_key == g, as_tuple=False).flatten()
        pair_rows = torch.nonzero(pair_graph == g, as_tuple=False).flatten()
        frame_slots = slots[:, pair_rows].t().cpu().numpy()
        # pair slots are GLOBAL key slots; index the global key-position array.
        key_pos_global = pos[key_index]
        offsets = (key_pos_global[frame_slots[:, 1]]
                   - key_pos_global[frame_slots[:, 0]]).cpu().numpy() \
            if len(frame_slots) else np.zeros((0, 3))
        local_slots = frame_slots - int(key_rows.min()) if len(key_rows) else \
            np.zeros((0, 2), dtype=np.int64)
        labels = batch.label_status[g] if g < len(batch.label_status) else "ok"
        frames.append(EvalFrame(
            curve_id=str(batch.curve_ids[g]), u=out["u"][key_rows].cpu().numpy(),
            y=y[key_rows].cpu().numpy(), pair_slots=local_slots.astype(np.int64),
            pair_offsets=offsets.astype(np.float64),
            direction=str(batch.frame_meta[g].get("direction", "forward"))
            if g < len(batch.frame_meta) else "forward",
            stratum=str(batch.frame_meta[g].get("stratum", ""))
            if g < len(batch.frame_meta) else "",
            intent_class=str(batch.frame_meta[g].get("intent_class", ""))
            if g < len(batch.frame_meta) else "",
            move_eligible=str(labels) == "ok",
            q_pred=float(out["q"][g].detach().cpu()),
            q_true=float(batch.supervision["q_true"][g].detach().cpu()),
            endpoint_logit=float(out["endpoint_logit"][g].detach().cpu()),
            endpoint_label=int(batch.supervision["y_endpoint"][g].detach().cpu())))
    return frames
