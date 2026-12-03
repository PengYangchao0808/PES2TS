"""Evaluation aggregation + paired cluster bootstrap (dual-decoder tracks).

Per-frame metric math lives in :mod:`pes2ts_v5.evaluation.frame_terms`; this
module aggregates CRG-macro results and runs the frozen 10,000-draw paired
curve bootstrap (seed root ``20261102``).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from pes2ts_v5.evaluation.frame_terms import (
    ATOM_DEAD_THRESHOLD,
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED_ROOT,
    CAP_HIT_THRESHOLD,
    CI_HIGH_PERCENTILE,
    CI_LOW_PERCENTILE,
    DENOM_EPS,
    DZR_PRED_THRESHOLD,
    DZR_TEACHER_THRESHOLD,
    EFFECTIVE_ATOM_THRESHOLD,
    FIXED_COVERAGE_TOPK,
    REPORT_SCHEMA,
    SIGN_PAIR_THRESHOLD,
    EvalError,
    EvalFrame,
    FrameTerms,
    exact_delta_d,
    fixed_coverage_at_k,
    frame_terms,
    soft_cosine,
    topk_pair_indices,
)


def _mean(values: Sequence[float | None]) -> float | None:
    picked = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(picked)) if picked else None


def _ratio(numerator: float, denominator: float) -> float | None:
    if not np.isfinite(denominator) or abs(denominator) < DENOM_EPS:
        return None
    return float(numerator / denominator)


def _curve_row(curve: str, terms: Sequence[FrameTerms]) -> dict[str, Any]:
    move_terms = [t for t in terms if t.move_eligible]
    if move_terms:
        rmse = float(np.sqrt(np.mean([t.mse for t in move_terms])))
        rmse_zero = float(np.sqrt(np.mean([t.mse_zero for t in move_terms])))
        cos = np.concatenate([t.cos_values for t in move_terms
                              if t.cos_values.size]) \
            if any(t.cos_values.size for t in move_terms) else np.zeros(0)
        n_atoms = int(sum(t.n_key_rows for t in move_terms))
        n_dead = int(sum(t.n_dead_atoms for t in move_terms))
        n_cap = int(sum(t.n_cap_hits for t in move_terms))
        move = {
            "rmse": rmse,
            "rmse_zero": _ratio(rmse, rmse_zero),
            "direction_at_3": _mean([t.fixed_direction for t in move_terms]),
            "topk_overlap": _mean([t.topk_overlap for t in move_terms]),
            "sign_accuracy": _mean([t.sign_accuracy for t in move_terms]),
            "pair_dead_rate": (
                float(sum(t.n_dead_pairs for t in move_terms))
                / float(max(sum(t.n_active_pairs for t in move_terms), 1))),
            "atom_dzr": float(n_dead) / float(max(n_atoms, 1)),
            "cap_hit_rate": float(n_cap) / float(max(n_atoms, 1)),
            "mean_cosine": float(cos.mean()) if cos.size else None,
            "n_frames": len(move_terms)}
    else:
        move = {"rmse": None, "rmse_zero": None, "direction_at_3": None,
                "topk_overlap": None, "sign_accuracy": None,
                "pair_dead_rate": None, "atom_dzr": None,
                "cap_hit_rate": None, "mean_cosine": None, "n_frames": 0}
    process = {
        "q_mae": _mean([t.q_abs_error for t in terms]),
        "q_rmse": (None if not any(t.q_sq_error is not None for t in terms)
                   else float(np.sqrt(np.mean(
                       [t.q_sq_error for t in terms
                        if t.q_sq_error is not None])))),
        "n_q_rows": int(sum(1 for t in terms if t.q_abs_error is not None)),
        "endpoint": _endpoint_block(terms),
        "ordering": _ordering_block(terms),
    }
    return {"curve_id": str(curve), "move": move, "process": process,
            "n_frames": len(terms)}


def _endpoint_block(terms: Sequence[FrameTerms]) -> dict[str, Any]:
    rows = [(t.endpoint_score, t.endpoint_label) for t in terms
            if t.endpoint_score is not None and t.endpoint_label is not None]
    if not rows:
        return {"n_rows": 0, "brier": None, "auprc": None, "auroc": None}
    scores = np.asarray([r[0] for r in rows], dtype=np.float64)
    labels = np.asarray([int(r[1]) for r in rows], dtype=np.int64)
    brier = float(np.mean((scores - labels) ** 2))
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    auprc = auroc = None
    if n_pos and n_neg:
        auprc = _average_precision(scores, labels)
        auroc = _auc_mann_whitney(scores, labels)
    return {"n_rows": int(labels.size), "n_pos": n_pos, "n_neg": n_neg,
            "prevalence": float(n_pos / labels.size), "brier": brier,
            "auprc": auprc, "auroc": auroc}


def _ordering_block(terms: Sequence[FrameTerms]) -> dict[str, Any]:
    grouped: dict[str, list[float]] = {}
    for term in terms:
        if term.q_abs_error is not None and term.move_eligible:
            grouped.setdefault(term.curve_id, []).append(term.q_abs_error)
    return {"n_curves_with_q": len(grouped),
            "note": ("ordering pairs are built from q_true gaps in training; "
                     "per-curve ordering accuracy is reported upstream")}


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    scores = scores[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(labels.sum()), 1)
    ap = 0.0
    previous = 0.0
    for p, r in zip(precision, recall):
        ap += p * (r - previous)
        previous = r
    return float(ap)


def _auc_mann_whitney(scores: np.ndarray, labels: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not positive.size or not negative.size:
        return float("nan")
    greater = sum(float((positive > n).sum()) + 0.5 * float((positive == n).sum())
                  for n in negative)
    return float(greater / (positive.size * negative.size))


def evaluate_frames(frames: Sequence[EvalFrame], *,
                    tau_end: float | None = None) -> dict[str, Any]:
    """Evaluate one role on one frame set (per-curve rows + pooled metrics)."""
    if not frames:
        raise EvalError("V661_EVAL_EMPTY", "no frames to evaluate")
    terms = [frame_terms(frame) for frame in frames]
    curve_ids = [frame.curve_id for frame in frames]
    curves = sorted(set(curve_ids))
    per_curve = [_curve_row(curve, [terms[i] for i, cid in enumerate(curve_ids)
                                    if cid == curve]) for curve in curves]
    move_rows = [row["move"] for row in per_curve]
    macro = {
        "rmse": _mean([r["rmse"] for r in move_rows]),
        "rmse_zero": _mean([r["rmse_zero"] for r in move_rows]),
        "direction_at_3": _mean([r["direction_at_3"] for r in move_rows]),
        "sign_accuracy": _mean([r["sign_accuracy"] for r in move_rows]),
        "pair_dead_rate": _mean([r["pair_dead_rate"] for r in move_rows]),
        "atom_dzr": _mean([r["atom_dzr"] for r in move_rows]),
        "cap_hit_rate": _mean([r["cap_hit_rate"] for r in move_rows]),
        "mean_cosine": _mean([r["mean_cosine"] for r in move_rows]),
        "n_curves": len(curves)}
    process_rows = [row["process"] for row in per_curve]
    endpoint = _merge_endpoint([r["endpoint"] for r in process_rows])
    process = {
        "q_mae": _mean([r["q_mae"] for r in process_rows]),
        "q_rmse": _mean([r["q_rmse"] for r in process_rows]),
        "n_q_rows": int(sum(r["n_q_rows"] for r in process_rows)),
        "endpoint": endpoint, "n_curves": len(curves),
        "tau_end": tau_end,
        "false_completion": (None if tau_end is None or endpoint["n_rows"] == 0
                             else None)}
    return {
        "schema": REPORT_SCHEMA,
        "n_frames": len(frames),
        "per_curve": per_curve,
        "pooled": {"move": macro, "process": process},
        "bootstrap": {"draws": BOOTSTRAP_DRAWS,
                      "seed_root": BOOTSTRAP_SEED_ROOT,
                      "unit": "curve (reaction cluster)"},
    }


def _merge_endpoint(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [b for b in blocks if b.get("n_rows")]
    if not rows:
        return {"n_rows": 0, "brier": None, "auprc": None, "auroc": None}
    return {
        "n_rows": int(sum(int(b["n_rows"]) for b in rows)),
        "n_pos": int(sum(int(b.get("n_pos", 0)) for b in rows)),
        "n_neg": int(sum(int(b.get("n_neg", 0)) for b in rows)),
        "brier": _mean([b.get("brier") for b in rows]),
        "auprc": _mean([b.get("auprc") for b in rows]),
        "auroc": _mean([b.get("auroc") for b in rows])}


def paired_curve_bootstrap(
        candidate: Mapping[str, float] | Sequence[Mapping[str, float]],
        baseline: Mapping[str, float] | Sequence[Mapping[str, float]], *,
        higher_is_better: bool, metric: str = "",
        draws: int = BOOTSTRAP_DRAWS,
        seed_root: int = BOOTSTRAP_SEED_ROOT) -> dict[str, Any]:
    """Paired curve-cluster bootstrap (10,000 draws, seed root 20261102)."""
    cand_seeds = _as_seed_tables(candidate)
    base_seeds = _as_seed_tables(baseline)
    if len(cand_seeds) != len(base_seeds):
        raise EvalError("V661_EVAL_BOOTSTRAP_SEEDS",
                        f"{len(cand_seeds)} vs {len(base_seeds)} seed tables")
    shared = sorted(set.intersection(
        *(set(t) for t in (*cand_seeds, *base_seeds))))
    all_candidate = set().union(*(set(t) for t in cand_seeds))
    all_baseline = set().union(*(set(t) for t in base_seeds))
    if not shared:
        raise EvalError("V661_EVAL_BOOTSTRAP_EMPTY",
                        "candidate and baseline share no curve")
    if int(draws) <= 0:
        raise EvalError("V661_EVAL_BOOTSTRAP_DRAWS",
                        f"draws must be positive, got {draws}")
    improvement = np.empty((len(cand_seeds), len(shared)))
    for s, (cand, base) in enumerate(zip(cand_seeds, base_seeds)):
        for c, curve in enumerate(shared):
            c_value, b_value = float(cand[curve]), float(base[curve])
            if not (np.isfinite(c_value) and np.isfinite(b_value)):
                raise EvalError(
                    "V661_EVAL_BOOTSTRAP_NONFINITE",
                    f"metric {metric!r} curve {curve!r}: {c_value}/{b_value}")
            improvement[s, c] = ((c_value - b_value) if higher_is_better
                                 else (b_value - c_value))
    rng = np.random.default_rng(int(seed_root))
    n = len(shared)
    draw_values = np.empty(int(draws))
    for d in range(int(draws)):
        pick = rng.integers(0, n, size=n)
        draw_values[d] = float(np.mean(improvement[:, pick]))
    point = float(np.mean(improvement))
    lower = float(np.percentile(draw_values, CI_LOW_PERCENTILE))
    upper = float(np.percentile(draw_values, CI_HIGH_PERCENTILE))
    n_nonpositive = int((draw_values <= 0.0).sum())
    return {
        "metric": str(metric), "higher_is_better": bool(higher_is_better),
        "unit": "curve (reaction cluster)", "n_curves": n,
        "n_seeds": len(cand_seeds), "draws": int(draws),
        "seed_root": int(seed_root), "point_estimate": point,
        "ci95": [lower, upper],
        "ci_percentiles": [CI_LOW_PERCENTILE, CI_HIGH_PERCENTILE],
        "n_draws_nonpositive": n_nonpositive,
        "p_one_sided": float((1 + n_nonpositive) / (int(draws) + 1)),
        "dropped_curves": {
            "n_candidate_only": len(all_candidate - set(shared)),
            "n_baseline_only": len(all_baseline - set(shared)),
            "note": "missing curves dropped on both sides; never imputed"}}


def paired_curve_bootstrap_multiseed(
        candidate: Sequence[Mapping[str, float]],
        baseline: Sequence[Mapping[str, float]], *,
        higher_is_better: bool, metric: str = "",
        draws: int = BOOTSTRAP_DRAWS,
        seed_root: int = BOOTSTRAP_SEED_ROOT) -> dict[str, Any]:
    """Confirmatory per-seed bootstrap: each seed resamples its OWN curves."""
    cand_seeds = _as_seed_tables(candidate)
    base_seeds = _as_seed_tables(baseline)
    if len(cand_seeds) != len(base_seeds) or len(cand_seeds) < 1:
        raise EvalError("V661_EVAL_BOOTSTRAP_SEEDS",
                        "multiseed bootstrap needs equally many seed tables")
    rng = np.random.default_rng(int(seed_root))
    per_seed: list[dict[str, Any]] = []
    for index, (cand, base) in enumerate(zip(cand_seeds, base_seeds)):
        shared = sorted(set(cand) & set(base))
        if not shared:
            raise EvalError("V661_EVAL_BOOTSTRAP_EMPTY",
                            f"seed index {index} shares no curve")
        signs = np.asarray([
            (float(cand[c]) - float(base[c])) if higher_is_better
            else (float(base[c]) - float(cand[c])) for c in shared])
        n = len(shared)
        values = np.empty(int(draws))
        for d in range(int(draws)):
            pick = rng.integers(0, n, size=n)
            values[d] = float(signs[pick].mean())
        per_seed.append({"seed_index": index, "n_curves": n,
                         "point_estimate": float(signs.mean()),
                         "ci95": [float(np.percentile(values, CI_LOW_PERCENTILE)),
                                  float(np.percentile(values, CI_HIGH_PERCENTILE))]})
    return {"metric": str(metric), "mode": "per_seed_independent",
            "draws": int(draws), "seed_root": int(seed_root),
            "per_seed": per_seed}


def _as_seed_tables(value: Mapping[str, float]
                    | Sequence[Mapping[str, float]]) -> list[Mapping[str, float]]:
    if isinstance(value, Mapping):
        return [dict(value)]
    tables = list(value)
    if not tables or not all(isinstance(t, Mapping) for t in tables):
        raise EvalError("V661_EVAL_BOOTSTRAP_INPUT",
                        "bootstrap input must be curve→value mapping(s)")
    return [dict(t) for t in tables]


__all__ = [
    "ATOM_DEAD_THRESHOLD", "BOOTSTRAP_DRAWS", "BOOTSTRAP_SEED_ROOT",
    "CAP_HIT_THRESHOLD", "DZR_PRED_THRESHOLD", "DZR_TEACHER_THRESHOLD",
    "EFFECTIVE_ATOM_THRESHOLD", "EvalError", "EvalFrame", "FIXED_COVERAGE_TOPK",
    "FrameTerms", "REPORT_SCHEMA", "SIGN_PAIR_THRESHOLD",
    "evaluate_frames", "exact_delta_d", "fixed_coverage_at_k", "frame_terms",
    "paired_curve_bootstrap", "paired_curve_bootstrap_multiseed", "soft_cosine",
    "topk_pair_indices",
]
