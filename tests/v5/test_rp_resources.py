"""Parallel resource summaries: speedup/efficiency hand calc, percentiles,
circuit breaker, W* lock, zero-denominator safety, Day-2 extrapolation."""
from __future__ import annotations

import pytest

from pes2ts_v5.evaluation.rp_resources import (
    circuit_breaker_events,
    extrapolate_day2,
    lock_wstar,
    summarize_parallel,
    summarize_w,
)


def rows(w: int, n_ep: int = 4, steps_per_ep: int = 5, s_per_step: float | None = None,
         **extra):
    """Per-step rows; W=1 takes 8 s/step, ideal scaling gives 8/W."""
    s = (8.0 / w) if s_per_step is None else s_per_step
    out = []
    for ep in range(n_ep):
        for k in range(steps_per_ep):
            out.append({"timestamp": 1000.0 + len(out), "W": w, "episode_id": f"ep_{ep}",
                        "step_id": k, "wall_s": s * (1.0 if k % 2 else 2.0),  # 8,16,8,16,8
                        "sync_wait_s": 0.5 * (w - 1), "commit_free_gib": 18.0 - 0.5 * w,
                        "vmmem_gib": 4.0 * w, "leftover_processes": 0, **extra})
    return out


def test_hand_calc_speedup_and_efficiency():
    s = summarize_parallel({1: rows(1), 2: rows(2), 4: rows(4)})
    per = s["per_w"]
    # W=1: 5 steps [16,8,16,8,16] -> 64 s/episode
    assert s["baseline_seconds_per_episode"] == pytest.approx(64.0)
    assert per["2"]["seconds_per_episode"] == pytest.approx(32.0)
    assert per["2"]["speedup_vs_w1"] == pytest.approx(2.0)
    assert per["2"]["efficiency"] == pytest.approx(1.0)
    assert per["4"]["speedup_vs_w1"] == pytest.approx(4.0)
    assert per["4"]["efficiency"] == pytest.approx(1.0)
    assert per["1"]["efficiency"] == pytest.approx(1.0)


def test_percentiles_and_sync_fraction():
    s = summarize_w(rows(2, n_ep=1))
    # W=2: per-step walls [8,4,8,4,8] -> P50=P95=P99=8; episode = 32
    assert s["step_wall_s"]["p50"] == pytest.approx(8.0)
    assert s["step_wall_s"]["p95"] == pytest.approx(8.0)
    assert s["step_wall_s"]["p99"] == pytest.approx(8.0)
    assert s["episode_wall_s"]["p50"] == pytest.approx(32.0)
    assert s["sync_wait_fraction"] == pytest.approx(2.5 / 32.0)
    assert s["host_commit_headroom_gib"] == pytest.approx(17.0 - 15.0)
    assert s["vmmem_peak_gib"] == pytest.approx(8.0)
    assert s["leftover_processes_max"] == 0


def test_missing_optional_columns_are_none_not_zero():
    s = summarize_w([{"wall_s": 1.0, "episode_id": "a"}])
    assert s["sync_wait_fraction"] is None and s["host_commit_headroom_gib"] is None
    assert s["vmmem_peak_gib"] is None


def test_baseline_required_and_empty_rejected():
    with pytest.raises(ValueError, match="BASELINE_MISSING"):
        summarize_parallel({2: rows(2)})
    with pytest.raises(ValueError, match="NO_SAMPLES"):
        summarize_w([])


def test_circuit_breaker_actions():
    events = circuit_breaker_events([
        {"timestamp": 1, "commit_free_gib": 11.9, "vmmem_gib": 5, "leftover_processes": 0},
        {"timestamp": 2, "commit_free_gib": 16.0, "vmmem_gib": 20.5, "leftover_processes": 0},
        {"timestamp": 3, "commit_free_gib": 16.0, "vmmem_gib": 5, "leftover_processes": 2},
        {"timestamp": 4, "commit_free_gib": 12.0, "vmmem_gib": 20.0, "leftover_processes": 0},
    ])
    assert [(x["rule"], x["action"]) for x in events] == [
        ("commit_below_floor", "downgrade"), ("vmmem_above_peak", "downgrade"),
        ("leftover_processes", "abort")]


def test_lock_wstar_stops_at_first_miss():
    per = {1: rows(1), 2: rows(2), 4: rows(4), 8: rows(8, s_per_step=1.5), 12: rows(12, s_per_step=0.9)}
    s = summarize_parallel(per)
    # W=8: 12 s/ep -> speedup 5.33, eta 0.67 < 0.70 -> stop
    lock = lock_wstar(s, min_efficiency=0.70)
    assert lock["w_star"] == 4
    assert lock["efficiency"] == pytest.approx(1.0)
    assert [c["passes"] for c in lock["candidates"]] == [True, True, True, False]
    assert lock_wstar(s, min_efficiency=0.6)["w_star"] == 12
    # W=12: 7.2 s/ep -> speedup 8.89, eta 0.74 (reached only once W=8 passes)
    assert s["per_w"]["12"]["efficiency"] == pytest.approx(64.0 / 7.2 / 12)


def test_lock_wstar_zero_denominator_no_match():
    s = summarize_parallel({1: rows(1), 2: rows(2, s_per_step=10.0)})
    assert s["per_w"]["2"]["speedup_vs_w1"] < 1.0
    assert lock_wstar(s)["w_star"] == 1


def test_extrapolate_day2_hours():
    out = extrapolate_day2(60.0, speedup=4.0)
    assert out["estimates"]["512"]["sequential_hours"] == pytest.approx(512 * 60 / 3600)
    assert out["estimates"]["512"]["parallel_hours"] == pytest.approx(512 * 60 / 3600 / 4)
    assert out["estimates"]["3200"]["parallel_hours"] == pytest.approx(3200 * 60 / 3600 / 4)
    assert extrapolate_day2(60.0, speedup=None)["estimates"]["512"]["parallel_hours"] is None
    with pytest.raises(ValueError):
        extrapolate_day2(0.0, speedup=1.0)
    with pytest.raises(ValueError):
        extrapolate_day2(1.0, speedup=0.0)
