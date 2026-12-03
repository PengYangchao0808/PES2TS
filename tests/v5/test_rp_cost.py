"""RP cost ledgers: retries billed separately, rejection counts, null-cost safety."""
from __future__ import annotations

import pytest

from pes2ts_core.contracts.rp_records import RPValidationCostV1
from pes2ts_core.flywheel import aggregate_costs
from pes2ts_v5.evaluation.rp_cost import (
    RPCostError,
    aggregate_run_cost,
    is_rejected,
    sampling_ledger,
    to_validation_cost,
    training_ledger,
    transition_attempts,
    validation_ledger,
)


def t(step=0, ep="ep_1", rxn="rxn_1", **kw):
    row = dict(reaction_id=rxn, episode_id=ep, step_id=step, step_status="ok",
               orca_status="NORMAL_TERMINATION", shield_intervened=False, shield_code="OK",
               n_attempts=1, n_energy_eval=2, n_gradient_eval=1, retry_count=0,
               cpu_seconds=3.0, wall_seconds=4.0, cost_missing_reason=None, evidence_ref=None)
    row.update(kw)
    return row


def e(ep="ep_1", rxn="rxn_1", **kw):
    row = dict(reaction_id=rxn, episode_id=ep, role="interaction_train", total_steps=1,
               total_energy_calls=2, total_gradient_calls=1, total_cpu_seconds=3.0,
               total_wall_seconds=4.0, cost_complete=True, censored_reason=None,
               verified_target_ts=True, optts_result="verified_target_ts", termination_reason="done")
    row.update(kw)
    return row


def test_scf_halving_retries_billed_as_separate_attempts():
    row = t(n_attempts=3, retry_count=2, n_energy_eval=7, n_gradient_eval=0, cpu_seconds=9.0)
    ledgers = transition_attempts(row)
    assert [x["cost_id"] for x in ledgers] == ["ep_1:0:a0", "ep_1:0:a1", "ep_1:0:a2"]
    assert [x["is_retry"] for x in ledgers] == [False, True, True]
    assert sum(x["N_energy"] for x in ledgers) == 7  # 3,2,2 split -- nothing lost
    assert all(x["cpu_seconds"] == 3.0 for x in ledgers)
    agg = aggregate_costs(ledgers)
    assert agg["N_energy"] == 7 and agg["cpu_seconds"] == 9.0 and agg["n_root_ledgers"] == 3


def test_rejected_actions_timeouts_failures_counted():
    rows = [t(0, shield_intervened=True, shield_code="REJECT_NONFINITE", old_log_prob=None),
            t(1, step_status="timeout", orca_status="ORCA_TIMEOUT"),
            t(2, step_status="failed", orca_status="FAILED")]
    led = sampling_ledger(rows, run_id="r1")
    c = led["counts"]
    assert c["n_rejected_actions"] == 1 and c["n_timeouts"] == 1 and c["n_failed_steps"] == 1
    assert led["aggregate"]["N_energy"] == 6
    assert is_rejected(rows[0]) and not is_rejected(rows[1])


def test_cache_hit_zero_cost_producer_kept():
    row = t(step_status="cache_hit", cpu_seconds=0.0, evidence_ref="ev:producer#42")
    led = transition_attempts(row)[0]
    assert led["cache_hit"] is True and led["N_energy"] == 0 and led["cpu_seconds"] == 0.0
    assert led["producer_ref"] == "ev:producer#42" and led["cost_source"] == "cache"
    assert sampling_ledger([row], run_id="r")["counts"]["n_cache_hits"] == 1


def test_missing_cost_is_none_with_reason():
    row = t(cpu_seconds=None, cost_missing_reason="censored_host_circuit_breaker")
    led = transition_attempts(row)[0]
    assert led["cpu_seconds"] is None
    assert led["cpu_seconds_reason"] == "censored_host_circuit_breaker"
    roll = sampling_ledger([row], run_id="r")
    assert roll["aggregate"]["cpu_seconds"] is None
    assert roll["missing_reasons"] == ["censored_host_circuit_breaker"]
    assert roll["counts"]["n_missing_cost"] == 1
    from pes2ts_core.flywheel import cost_ledger
    with pytest.raises(ValueError, match="MISSING_COST_NEEDS_REASON"):
        cost_ledger(cost_id="c", n_energy=0, n_gradient=0, n_hessian=0, n_optts_trials=0,
                    cpu_seconds=None)


def test_training_ledger_only_interaction_train_role():
    eps = [e("ep_1"), e("ep_2", role="checkpoint_select"), e("ep_3", rxn="rxn_2")]
    rows = [t(0, "ep_1"), t(0, "ep_2"), t(0, "ep_3")]
    led = training_ledger(eps, rows, run_id="r")
    assert led["n_episodes"] == 2 and led["n_transitions"] == 2
    assert {x["episode_id"] for x in led["ledgers"]} == {"ep_1", "ep_3"}


def test_aggregate_run_cost_zero_success_denominator_is_none():
    eps = [e("ep_1"), e("ep_2", verified_target_ts=False, optts_result="failed")]
    per = aggregate_run_cost(eps, [t(0, "ep_1"), t(0, "ep_2")])
    p = per["rxn_1"]
    assert p["n_successes"] == 1 and p["cost_per_success"] == 8.0
    assert p["N_OptTS_trials"] == 2 and p["wall_seconds"] == 8.0
    assert p["cpu_core_hours"] == pytest.approx(6.0 / 3600)
    none = aggregate_run_cost([e(verified_target_ts=False, optts_result="failed")], [t()])["rxn_1"]
    assert none["cost_per_success"] is None and none["n_successes"] == 0
    rec = to_validation_cost(p)
    assert isinstance(rec, RPValidationCostV1) and rec.cost_per_success == 8.0


def test_incomplete_cost_flag_and_refusal():
    eps = [e(verified_target_ts=False, optts_result="failed", cost_complete=False,
             censored_reason="censored_budget", total_cpu_seconds=None, total_wall_seconds=None)]
    p = aggregate_run_cost(eps, [t(cpu_seconds=None, cost_missing_reason="censored_budget")])["rxn_1"]
    assert p["cost_complete"] is False and "censored_budget" in p["missing_reason"]
    assert p["wall_seconds"] is None and p["cost_per_success"] is None
    with pytest.raises(RPCostError) as exc:
        to_validation_cost(p)
    assert exc.value.code == "COST_INCOMPLETE"
    led = validation_ledger(eps, [t(cpu_seconds=None, cost_missing_reason="censored_budget")],
                            run_id="r")
    assert led["cost_complete"] is False and led["kind"] == "validation"


def test_timeouts_counted_from_episode_termination():
    eps = [e(termination_reason="wall_timeout")]
    p = aggregate_run_cost(eps, [t()])["rxn_1"]
    assert p["n_timeouts"] == 1
    with pytest.raises(RPCostError):
        transition_attempts(t(n_attempts=0))
