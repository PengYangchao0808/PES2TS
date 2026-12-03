"""Six-arm same-budget benchmark: fixture-blind evaluation, paired bootstrap
determinism, oracle exclusion from the ranking, four frozen report writers."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from pes2ts_v5.evaluation.rp_benchmark import (
    ARM_V7_ORACLE,
    ARM_V7A_BC,
    ARM_V7B_FLOW,
    ARMS,
    REPORT_FILES,
    ArmBudget,
    RPBenchmarkError,
    common_budget,
    evaluate_arm,
    evaluate_arms,
    holm_adjust,
    paired_curve_bootstrap,
    run_input_sha,
    write_report,
)


def make_reader(seed: int, *, n_rxn: int = 40, success_every: int = 3, cost: float = 10.0):
    import numpy as np

    rng = np.random.RandomState(seed)
    episodes, transitions = [], []
    for i in range(n_rxn):
        ep = f"ep_{i}"
        ok = (i % success_every == 0)
        episodes.append(dict(reaction_id=f"rxn_{i:03d}", episode_id=ep, role="checkpoint_select",
                             verified_target_ts=ok, censored_reason=None, total_steps=5,
                             total_energy_calls=6, total_wall_seconds=cost * (1 + 0.1 * i),
                             total_cpu_seconds=cost, cost_complete=True,
                             curve_direction_score=0.5 + 0.1 * rng.rand(),
                             curve_flow_error=0.2 * rng.rand(), curve_coverage=0.7,
                             optts_result="verified_target_ts" if ok else "failed"))
        for k in range(5):
            transitions.append(dict(reaction_id=f"rxn_{i:03d}", episode_id=ep, step_id=k,
                                    step_status="ok", orca_status="OK", shield_intervened=False,
                                    shield_code="OK", n_attempts=1, n_energy_eval=1,
                                    n_gradient_eval=1, retry_count=0, cpu_seconds=2.0,
                                    wall_seconds=2.0, cost_missing_reason=None))
    return SimpleNamespace(episodes=episodes, transitions=transitions,
                           run_manifest={"run_id": f"run_{seed}"}, resume_index=lambda: {})


def test_evaluate_arm_fixture_blind_and_budget():
    r = make_reader(1)
    full = evaluate_arm(r, ARM_V7A_BC, ArmBudget())
    assert full["n_episodes"] == 40 and full["metric_source"] == "episode_records"
    assert full["metrics"]["success_rate"] == pytest.approx(14 / 40)
    half = evaluate_arm(r, ARM_V7A_BC, ArmBudget(episodes=20))
    assert half["n_episodes"] == 20 and half["n_episodes"] != full["n_episodes"]
    ids = [f"rxn_{i:03d}" for i in range(5)]
    sub = evaluate_arm(r, ARM_V7A_BC, ArmBudget(reaction_ids=ids))
    assert sub["n_episodes"] == 5 and set(sub["per_reaction"]) == set(ids)
    wall = evaluate_arm(r, ARM_V7A_BC, ArmBudget(max_wall_seconds=25.0))
    assert wall["n_episodes"] == 2  # 10 + 11 = 21 <= 25, next would exceed
    with pytest.raises(RPBenchmarkError) as exc:
        evaluate_arm(r, "V7-NOPE", ArmBudget())
    assert exc.value.code == "ARM_UNKNOWN"


def test_reward_never_a_selection_metric():
    r = make_reader(1)
    res = evaluate_arm(r, ARM_V7B_FLOW, ArmBudget())
    assert not any("reward" in k for k in res["metrics"])
    from pes2ts_v5.evaluation import rp_benchmark as rb

    orig = dict(res["metrics"])
    orig["reward_total"] = 1.0
    with pytest.raises(RPBenchmarkError) as exc:
        rb._assert_independent(orig)
    assert exc.value.code == "METRIC_NOT_INDEPENDENT"
    assert all(a in ARMS for a in (ARM_V7A_BC, ARM_V7B_FLOW, ARM_V7_ORACLE))


def test_common_budget_is_intersection():
    a, b = make_reader(1), make_reader(2, n_rxn=10)
    budget = common_budget({ARM_V7A_BC: a, ARM_V7B_FLOW: b})
    assert len(budget.reaction_ids) == 10


def test_oracle_excluded_from_ranking():
    readers = {ARM_V7A_BC: make_reader(1, success_every=3), ARM_V7B_FLOW: make_reader(2, success_every=2),
               ARM_V7_ORACLE: make_reader(3, success_every=1)}
    out = evaluate_arms(readers, common_budget(readers))
    arms = [x["arm"] for x in out["ranking"]]
    assert ARM_V7_ORACLE not in arms and set(arms) == {ARM_V7A_BC, ARM_V7B_FLOW}
    assert out["ranking"][0]["arm"] == ARM_V7B_FLOW  # higher success rate wins
    assert out["arms"][ARM_V7_ORACLE]["privileged"] is True
    assert out["excluded_privileged"] == [ARM_V7_ORACLE]


def test_paired_bootstrap_deterministic_and_group_based():
    import numpy as np

    rng = np.random.RandomState(0)
    groups = [f"g{i:03d}" for i in range(60)]
    a = {g: float(rng.rand()) for g in groups}
    b = {g: a[g] + 0.2 + 0.05 * float(rng.rand()) for g in groups}
    r1 = paired_curve_bootstrap({ARM_V7A_BC: a, ARM_V7B_FLOW: b}, ARM_V7A_BC, ARM_V7B_FLOW,
                                n_draws=2000, seed=17)
    r2 = paired_curve_bootstrap({ARM_V7A_BC: a, ARM_V7B_FLOW: b}, ARM_V7A_BC, ARM_V7B_FLOW,
                                n_draws=2000, seed=17)
    assert r1 == r2 and r1["n_groups"] == 60
    assert r1["observed_diff"] == pytest.approx(np.mean([b[g] - a[g] for g in groups]))
    assert r1["ci95"][0] > 0 and r1["p_value_two_sided"] == 0.0
    assert r1["significant_ci_excludes_zero"]
    assert paired_curve_bootstrap({ARM_V7A_BC: a, ARM_V7B_FLOW: b}, ARM_V7A_BC, ARM_V7B_FLOW,
                                  seed=18)["ci95"] != r1["ci95"]
    with pytest.raises(RPBenchmarkError):
        paired_curve_bootstrap({ARM_V7A_BC: a}, ARM_V7A_BC, ARM_V7B_FLOW)


def test_holm_adjust():
    out = holm_adjust({"x": 0.01, "y": 0.04, "z": 0.03})
    assert out["x"]["p_adj"] == pytest.approx(0.03) and out["x"]["reject"]
    assert out["y"]["p_adj"] == pytest.approx(0.06) and not out["y"]["reject"]  # monotone max(0.06, 1*0.04)
    assert out["z"]["p_adj"] == pytest.approx(0.06) and not out["z"]["reject"]
    assert [out[k]["rank"] for k in out] == [0, 2, 1]


def test_four_report_writers_exact_names(tmp_path):
    r = make_reader(1)
    sha = run_input_sha(r)
    assert len(sha) == 64
    for name in REPORT_FILES:
        p = write_report(tmp_path, name, run_ids=["run_1"], sha={"run_1": sha},
                         metrics={"success_rate": 0.35}, verdicts={"pass": True}, fake_vs_real="fake")
        assert p.name == name and p.parent == tmp_path and p.exists()
        doc = json.loads(p.read_text(encoding="utf-8"))
        assert set(doc) >= {"schema_version", "generated_at", "inputs", "metrics", "verdicts",
                            "fake_vs_real"}
        assert doc["inputs"] == {"run_ids": ["run_1"], "sha": {"run_1": sha}}
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(REPORT_FILES)
    assert REPORT_FILES == ("local_orca_smoke_and_stress.json", "oracle_32_report.json",
                            "v7a_bc_vs_v7b_flow_128.json", "mini_ppo_10iter_diag.json")
    with pytest.raises(RPBenchmarkError):
        write_report(tmp_path, "other.json", run_ids=[], sha={}, metrics={}, verdicts={},
                     fake_vs_real="fake")
    with pytest.raises(RPBenchmarkError):
        write_report(tmp_path, REPORT_FILES[0], run_ids=[], sha="", metrics={}, verdicts={},
                     fake_vs_real="unknown")
    # scalar sha is expanded per run id; path str also accepted
    p = write_report(str(tmp_path / "sub"), REPORT_FILES[1], run_ids=["a", "b"], sha="ab" * 32,
                     metrics={}, verdicts={}, fake_vs_real="real")
    assert json.loads(p.read_text(encoding="utf-8"))["inputs"]["sha"] == {"a": "ab" * 32, "b": "ab" * 32}
