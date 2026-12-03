"""Parallel-rollout resource accounting for the RP-RL sprint.

* :func:`summarize_parallel` -- per worker count ``W``: wall per episode, speedup
  vs the ``W=1`` baseline, efficiency ``eta(W) = speedup / W``, P50/P95/P99 of
  per-step and per-episode wall, batch sync-wait fraction, host commit headroom
  (floor 15 GiB) and vmmem peak.
* :func:`circuit_breaker_events` -- ``commit_free < 12 GiB`` or
  ``vmmem > 20 GiB`` -> ``downgrade``; ``leftover_processes > 0`` -> ``abort``.
* :func:`lock_wstar` -- largest ``W`` whose efficiency stays >= threshold.
* :func:`extrapolate_day2` -- sequential / parallel hour estimates.

Rows are plain mappings (``resource_samples`` JSONL) with ``wall_s`` and
optional ``sync_wait_s``, ``commit_free_gib``, ``vmmem_gib``,
``leftover_processes``, ``episode_id``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

HOST_COMMIT_FLOOR_GIB = 15.0
VMMEM_PEAK_GIB = 20.0
CIRCUIT_BREAK_COMMIT_GIB = 12.0
PERCENTILES = (50, 95, 99)
Row = Mapping[str, Any]


class RPResourceError(ValueError):
    """Typed rejection for malformed resource samples."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _pct(values: Iterable[float | None]) -> dict[str, float | None]:
    vals = np.asarray([float(v) for v in values if v is not None], dtype=float)
    if vals.size == 0:
        return {f"p{p}": None for p in PERCENTILES}
    q = np.percentile(vals, PERCENTILES)
    return {f"p{p}": float(x) for p, x in zip(PERCENTILES, q, strict=True)}


def _col(rows: list[Row], key: str) -> list[float | None]:
    return [r.get(key) for r in rows]


def summarize_w(rows: Iterable[Row], *, baseline_seconds_per_episode: float | None = None,
                baseline_w: int = 1, host_commit_floor_gib: float = HOST_COMMIT_FLOOR_GIB
                ) -> dict[str, Any]:
    """Summarise one worker count.  ``rows`` are per-step samples carrying ``wall_s``."""
    samples = list(rows)
    if not samples:
        raise RPResourceError("NO_SAMPLES", "empty resource sample list")
    wall = [r.get("wall_s") for r in samples]
    if any(w is None or w < 0 for w in wall):
        raise RPResourceError("WALL_INVALID", "every sample needs a non-negative wall_s")
    total_wall = float(sum(w for w in wall if w is not None))
    episodes = sorted({str(r["episode_id"]) for r in samples if r.get("episode_id") is not None})
    n_episodes = len(episodes) or 1
    by_episode: dict[str, float] = {}
    for r in samples:
        if r.get("episode_id") is not None:
            by_episode[str(r["episode_id"])] = by_episode.get(str(r["episode_id"]), 0.0) + float(
                r["wall_s"])
    sec_per_episode = total_wall / n_episodes
    base = baseline_seconds_per_episode
    speedup = None if base is None or sec_per_episode <= 0 else base / sec_per_episode
    sync = _col(samples, "sync_wait_s")
    sync_total = None if any(s is None for s in sync) else float(sum(s for s in sync if s is not None))  # type: ignore[arg-type]
    commit = [c for c in _col(samples, "commit_free_gib") if c is not None]
    vmmem = [v for v in _col(samples, "vmmem_gib") if v is not None]
    return {
        "n_samples": len(samples), "n_episodes": n_episodes,
        "seconds_per_episode": sec_per_episode,
        "speedup_vs_w1": speedup,
        "step_wall_s": _pct(wall),
        "episode_wall_s": _pct(by_episode.values()),
        "sync_wait_fraction": (None if sync_total is None or total_wall <= 0
                               else sync_total / total_wall),
        "host_commit_min_free_gib": float(min(commit)) if commit else None,
        "host_commit_headroom_gib": (float(min(commit)) - host_commit_floor_gib) if commit else None,
        "vmmem_peak_gib": float(max(vmmem)) if vmmem else None,
        "leftover_processes_max": max((int(r.get("leftover_processes") or 0) for r in samples),
                                      default=0),
    }


def summarize_parallel(samples_per_w: Mapping[int, Iterable[Row]], *,
                       baseline_w: int = 1, host_commit_floor_gib: float = HOST_COMMIT_FLOOR_GIB
                       ) -> dict[str, Any]:
    """``{W: rows}`` -> per-W summaries + ``efficiency(W) = speedup(W) / W``."""
    if baseline_w not in samples_per_w:
        raise RPResourceError("BASELINE_MISSING", f"worker count W={baseline_w} is required")
    base_rows = list(samples_per_w[baseline_w])
    base = summarize_w(base_rows, host_commit_floor_gib=host_commit_floor_gib)
    baseline_s = float(base["seconds_per_episode"])
    per_w: dict[str, Any] = {}
    for w in sorted(samples_per_w):
        s = summarize_w(list(samples_per_w[w]), baseline_seconds_per_episode=baseline_s,
                        baseline_w=baseline_w, host_commit_floor_gib=host_commit_floor_gib)
        s["W"] = int(w)
        s["efficiency"] = None if s["speedup_vs_w1"] is None else s["speedup_vs_w1"] / float(w)
        per_w[str(w)] = s
    return {"baseline_w": baseline_w, "baseline_seconds_per_episode": baseline_s,
            "host_commit_floor_gib": host_commit_floor_gib, "per_w": per_w}


def circuit_breaker_events(rows: Iterable[Row], *,
                           commit_floor_gib: float = CIRCUIT_BREAK_COMMIT_GIB,
                           vmmem_peak_gib: float = VMMEM_PEAK_GIB) -> list[dict[str, Any]]:
    """Every sample breaching a limit -> event with action ``downgrade`` / ``abort``."""
    events: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        ts = r.get("timestamp", i)
        commit, vmmem = r.get("commit_free_gib"), r.get("vmmem_gib")
        leftover = int(r.get("leftover_processes") or 0)
        if commit is not None and float(commit) < commit_floor_gib:
            events.append({"timestamp": ts, "index": i, "rule": "commit_below_floor",
                           "value": float(commit), "limit_gib": commit_floor_gib,
                           "action": "downgrade"})
        if vmmem is not None and float(vmmem) > vmmem_peak_gib:
            events.append({"timestamp": ts, "index": i, "rule": "vmmem_above_peak",
                           "value": float(vmmem), "limit_gib": vmmem_peak_gib,
                           "action": "downgrade"})
        if leftover > 0:
            events.append({"timestamp": ts, "index": i, "rule": "leftover_processes",
                           "value": leftover, "limit_gib": None, "action": "abort"})
    return events


def lock_wstar(summary: Mapping[str, Any], *, min_efficiency: float = 0.70,
               min_speedup: float = 1.0) -> dict[str, Any]:
    """Largest W (ascending, stopping at the first miss) with eta >= min_efficiency."""
    per_w = summary["per_w"] if "per_w" in summary else summary
    candidates: list[dict[str, Any]] = []
    w_star: int | None = None
    for key in sorted(per_w, key=lambda k: int(k)):
        s = per_w[key]
        eff, spd = s.get("efficiency"), s.get("speedup_vs_w1")
        ok = eff is not None and spd is not None and eff >= min_efficiency and spd >= min_speedup
        candidates.append({"W": int(key), "efficiency": eff, "speedup": spd, "passes": ok})
        if ok and (w_star is None or int(key) >= w_star):
            w_star = int(key)
        elif w_star is not None:
            break
    return {"w_star": w_star, "min_efficiency": min_efficiency, "min_speedup": min_speedup,
            "speedup": None if w_star is None else per_w[str(w_star)]["speedup_vs_w1"],
            "efficiency": None if w_star is None else per_w[str(w_star)]["efficiency"],
            "candidates": candidates}


def extrapolate_day2(seconds_per_episode: float, *, speedup: float | None,
                     episodes: Iterable[int] = (512, 3200)) -> dict[str, Any]:
    """Sequential and parallel wall-clock hour estimates for Day-2 budgets."""
    if seconds_per_episode <= 0:
        raise RPResourceError("RATE_INVALID", f"seconds_per_episode={seconds_per_episode}")
    if speedup is not None and speedup <= 0:
        raise RPResourceError("SPEEDUP_INVALID", f"speedup={speedup}")
    estimates = {str(n): {"episodes": int(n),
                          "sequential_hours": seconds_per_episode * int(n) / 3600.0,
                          "parallel_hours": (None if speedup is None
                                             else seconds_per_episode * int(n) / 3600.0 / speedup)}
                 for n in episodes}
    return {"seconds_per_episode": seconds_per_episode, "speedup": speedup, "estimates": estimates}


__all__ = [
    "CIRCUIT_BREAK_COMMIT_GIB", "HOST_COMMIT_FLOOR_GIB", "PERCENTILES", "RPResourceError",
    "VMMEM_PEAK_GIB", "circuit_breaker_events", "extrapolate_day2", "lock_wstar",
    "summarize_parallel", "summarize_w",
]
