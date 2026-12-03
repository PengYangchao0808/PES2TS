"""Six-arm same-budget RP-RL benchmark harness (V6-BASE, V7-A..D, V7-ORACLE).

Selection for *test* results uses independent episode metrics only
(``success_rate`` = verified target TS, curve quality, cost per success,
censoring); training reward is never a criterion -- :func:`evaluate_arm`
asserts the metric block carries no reward field.  V7-ORACLE is privileged
(reference-aware) and excluded from the deployable ranking.  Significance is a
paired bootstrap over canonical reaction groups with Holm correction.

Four frozen report file names are emitted by dedicated writers (schema:
``schema_version, generated_at, inputs{run_ids, sha}, metrics, verdicts,
fake_vs_real``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pes2ts_core.utils.hashing import stable_json_dumps
from pes2ts_v5.evaluation.rp_cost import aggregate_run_cost

ARM_V6_BASE = "V6-BASE"
ARM_V7A_BC = "V7-A Frozen-BC"
ARM_V7B_FLOW = "V7-B Flow"
ARM_V7C_PPO_KL = "V7-C PPO-KL"
ARM_V7D_PPO_FLOW = "V7-D PPO+Flow"
ARM_V7_ORACLE = "V7-ORACLE"
ARMS = (ARM_V6_BASE, ARM_V7A_BC, ARM_V7B_FLOW, ARM_V7C_PPO_KL, ARM_V7D_PPO_FLOW, ARM_V7_ORACLE)
PRIVILEGED_ARMS = frozenset({ARM_V7_ORACLE})
DEPLOYABLE_ARMS = tuple(a for a in ARMS if a not in PRIVILEGED_ARMS)
METRIC_SOURCE = "episode_records"
#: Higher is better unless listed in LOWER_IS_BETTER.
INDEPENDENT_METRICS = ("success_rate", "curve_direction_score", "curve_flow_error",
                       "curve_coverage", "censored_fraction", "mean_steps",
                       "wall_seconds_per_episode", "energy_calls_per_episode",
                       "cost_per_success")
LOWER_IS_BETWEEN = frozenset({"curve_flow_error", "censored_fraction", "mean_steps",
                              "wall_seconds_per_episode", "energy_calls_per_episode",
                              "cost_per_success"})
FORBIDDEN_METRIC_TOKENS = ("reward",)
REPORT_SCHEMA_VERSION = "pes2ts_rp_benchmark_report_v1"
REPORT_LOCAL_ORCA = "local_orca_smoke_and_stress.json"
REPORT_ORACLE_32 = "oracle_32_report.json"
REPORT_BC_VS_FLOW = "v7a_bc_vs_v7b_flow_128.json"
REPORT_MINI_PPO = "mini_ppo_10iter_diag.json"
REPORT_FILES = (REPORT_LOCAL_ORCA, REPORT_ORACLE_32, REPORT_BC_VS_FLOW, REPORT_MINI_PPO)
FAKE_VS_REAL = ("fake", "real", "mixed")
Row = Mapping[str, Any]


class RPBenchmarkError(ValueError):
    """Typed rejection for benchmark misuse."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class ArmBudget:
    """Same budget for every arm: episode cap and/or reaction whitelist."""

    episodes: int | None = None
    reaction_ids: Sequence[str] | None = None
    max_wall_seconds: float | None = None


def _mean(values: Sequence[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _assert_independent(metrics: Mapping[str, Any]) -> None:
    bad = [k for k in metrics if any(tok in k.lower() for tok in FORBIDDEN_METRIC_TOKENS)]
    if bad or not set(metrics) <= set(INDEPENDENT_METRICS):
        raise RPBenchmarkError("METRIC_NOT_INDEPENDENT",
                               f"reward-derived/unknown metric keys {bad or sorted(set(metrics) - set(INDEPENDENT_METRICS))}")


def evaluate_arm(run_reader: Any, arm: str, budget: ArmBudget) -> dict[str, Any]:
    """Independent-metric evaluation of one arm on a finished run (read-only)."""
    if arm not in ARMS:
        raise RPBenchmarkError("ARM_UNKNOWN", f"{arm!r} not in {list(ARMS)}")
    episodes = list(run_reader.episodes)
    transitions = list(run_reader.transitions)
    if budget.reaction_ids is not None:
        allowed = set(budget.reaction_ids)
        episodes = [e for e in episodes if e.get("reaction_id") in allowed]
        transitions = [t for t in transitions if t.get("reaction_id") in allowed]
    if budget.episodes is not None:
        if budget.episodes < 1:
            raise RPBenchmarkError("BUDGET_INVALID", f"episodes={budget.episodes}")
        # Record order (sampling order), never outcome-dependent selection.
        episodes = episodes[: budget.episodes]
        keep = {e.get("episode_id") for e in episodes}
        transitions = [t for t in transitions if t.get("episode_id") in keep]
    if budget.max_wall_seconds is not None:
        acc, kept = 0.0, []
        for e in episodes:
            w = e.get("total_wall_seconds")
            if w is None or acc + float(w) > budget.max_wall_seconds:
                break
            acc += float(w)
            kept.append(e)
        keep = {e.get("episode_id") for e in kept}
        episodes, transitions = kept, [t for t in transitions if t.get("episode_id") in keep]
    n = len(episodes)
    cost = aggregate_run_cost(episodes, transitions)
    wall = [e.get("total_wall_seconds") for e in episodes]
    energy = [e.get("total_energy_calls") for e in episodes]
    successes = sum(1 for e in episodes if e.get("verified_target_ts") is True)
    metrics: dict[str, Any] = {
        "success_rate": successes / n if n else None,
        "curve_direction_score": _mean([e.get("curve_direction_score") for e in episodes]),
        "curve_flow_error": _mean([e.get("curve_flow_error") for e in episodes]),
        "curve_coverage": _mean([e.get("curve_coverage") for e in episodes]),
        "censored_fraction": (sum(1 for e in episodes if e.get("censored_reason")) / n) if n else None,
        "mean_steps": _mean([e.get("total_steps") for e in episodes]),
        "wall_seconds_per_episode": _mean(wall),
        "energy_calls_per_episode": _mean(energy),
        "cost_per_success": (None if successes == 0 or any(w is None for w in wall)
                             else float(sum(w for w in wall if w is not None)) / successes),
    }
    _assert_independent(metrics)
    return {"arm": arm, "privileged": arm in PRIVILEGED_ARMS, "budget": {
                "episodes": budget.episodes, "max_wall_seconds": budget.max_wall_seconds,
                "n_reaction_ids": None if budget.reaction_ids is None else len(budget.reaction_ids)},
            "n_episodes": n, "n_successes": successes,
            "n_censored": sum(1 for e in episodes if e.get("censored_reason")),
            "metric_source": METRIC_SOURCE, "metrics": metrics, "per_reaction": cost}


def common_budget(readers: Mapping[str, Any]) -> ArmBudget:
    """Reaction ids present in every arm (same-budget guarantee)."""
    if not readers:
        raise RPBenchmarkError("NO_ARMS", "readers is empty")
    common: set[str] | None = None
    for reader in readers.values():
        ids = {str(e.get("reaction_id")) for e in reader.episodes}
        common = ids if common is None else (common & ids)
    return ArmBudget(reaction_ids=sorted(common or set()))


def evaluate_arms(readers: Mapping[str, Any], budget: ArmBudget) -> dict[str, Any]:
    """Evaluate every arm on the same budget and rank the deployable arms."""
    results = {arm: evaluate_arm(reader, arm, budget) for arm, reader in readers.items()}
    deployable = [r for a, r in results.items() if a not in PRIVILEGED_ARMS]

    def _key(r: dict[str, Any]) -> tuple:
        m = r["metrics"]
        sr = -(m["success_rate"] if m["success_rate"] is not None else -1.0)
        cps = m["cost_per_success"] if m["cost_per_success"] is not None else float("inf")
        return (sr, cps)

    ranking = [{"rank": i + 1, "arm": r["arm"], **{k: r["metrics"][k] for k in
                 ("success_rate", "cost_per_success")}}
               for i, r in enumerate(sorted(deployable, key=_key))]
    return {"budget": {"episodes": budget.episodes, "n_reaction_ids":
                       None if budget.reaction_ids is None else len(budget.reaction_ids)},
            "arms": results, "ranking": ranking, "excluded_privileged": sorted(PRIVILEGED_ARMS),
            "selection_criterion": "success_rate desc, cost_per_success asc (independent metrics)"}


def paired_curve_bootstrap(per_reaction: Mapping[str, Mapping[str, float]], arm_a: str,
                           arm_b: str, *, n_draws: int = 10_000, seed: int = 17) -> dict[str, Any]:
    """Paired bootstrap of mean(b - a) over canonical reaction groups (common ids)."""
    for arm in (arm_a, arm_b):
        if arm not in per_reaction:
            raise RPBenchmarkError("ARM_UNKNOWN", f"{arm!r} missing from per_reaction")
    groups = sorted(set(per_reaction[arm_a]) & set(per_reaction[arm_b]))
    if not groups:
        raise RPBenchmarkError("NO_COMMON_GROUPS", "arms share no reaction groups")
    diff = np.asarray([float(per_reaction[arm_b][g]) - float(per_reaction[arm_a][g])
                       for g in groups], dtype=float)
    rng = np.random.RandomState(int(seed))
    n = len(groups)
    idx = rng.randint(0, n, size=(int(n_draws), n))
    means = diff[idx].mean(axis=1)
    observed = float(diff.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_le = float(np.mean(means <= 0.0))
    p_ge = float(np.mean(means >= 0.0))
    return {"arm_a": arm_a, "arm_b": arm_b, "n_groups": n, "observed_diff": observed,
            "ci95": [float(lo), float(hi)], "p_value_two_sided": float(min(1.0, 2 * min(p_le, p_ge))),
            "n_draws": int(n_draws), "seed": int(seed), "significant_ci_excludes_zero": bool(lo > 0 or hi < 0)}


def holm_adjust(p_values: Mapping[str, float], *, alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm step-down correction; returns ``{test: {p, p_adj, reject}}``."""
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    out: dict[str, dict[str, Any]] = {}
    running = 0.0
    for rank, (name, p) in enumerate(ordered):
        adj = min(1.0, max(running, (m - rank) * float(p)))
        running = adj
        out[name] = {"p": float(p), "p_adj": adj, "reject": bool(adj < alpha), "rank": rank}
    return dict(sorted(out.items()))


def run_input_sha(run_reader: Any) -> str:
    """sha256 over the run manifest and every record sha (sorted)."""
    import hashlib

    parts = [stable_json_dumps(run_reader.run_manifest)]
    parts += [str(v["last_record_sha256"]) for v in run_reader.resume_index().values()]
    parts += [stable_json_dumps(e) for e in run_reader.episodes]
    return hashlib.sha256("\n".join(sorted(parts)).encode("utf-8")).hexdigest()


def write_report(out_dir: str | Path, filename: str, *, run_ids: Sequence[str], sha: Mapping[str, str] | str,
                 metrics: Mapping[str, Any], verdicts: Mapping[str, Any], fake_vs_real: str) -> Path:
    """Write one of the four frozen report files (exact names, frozen top-level schema)."""
    if filename not in REPORT_FILES:
        raise RPBenchmarkError("REPORT_NAME_UNKNOWN", f"{filename!r} not in {list(REPORT_FILES)}")
    if fake_vs_real not in FAKE_VS_REAL:
        raise RPBenchmarkError("FAKE_VS_REAL_INVALID", f"{fake_vs_real!r} not in {list(FAKE_VS_REAL)}")
    doc = {"schema_version": REPORT_SCHEMA_VERSION,
           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "inputs": {"run_ids": list(run_ids), "sha": dict(sha) if isinstance(sha, Mapping)
                      else {rid: sha for rid in run_ids}},
           "metrics": dict(metrics), "verdicts": dict(verdicts), "fake_vs_real": fake_vs_real}
    path = Path(out_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stable_json_dumps(doc) + "\n", encoding="utf-8")
    return path


__all__ = [
    "ARMS", "ARM_V6_BASE", "ARM_V7A_BC", "ARM_V7B_FLOW", "ARM_V7C_PPO_KL", "ARM_V7D_PPO_FLOW",
    "ARM_V7_ORACLE", "DEPLOYABLE_ARMS", "FAKE_VS_REAL", "INDEPENDENT_METRICS",
    "LOWER_IS_BETWEEN", "METRIC_SOURCE", "PRIVILEGED_ARMS", "REPORT_BC_VS_FLOW",
    "REPORT_FILES", "REPORT_LOCAL_ORCA", "REPORT_MINI_PPO", "REPORT_ORACLE_32",
    "REPORT_SCHEMA_VERSION", "ArmBudget", "RPBenchmarkError", "common_budget", "evaluate_arm",
    "evaluate_arms", "holm_adjust", "paired_curve_bootstrap", "run_input_sha", "write_report",
]
